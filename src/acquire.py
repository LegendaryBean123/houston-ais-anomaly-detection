"""Download the NOAA bulk AIS archive one day at a time and clip it to the study area.

Each daily file is a zipped nationwide CSV of roughly 320 MB (~2.5 GB expanded,
tens of millions of rows). The full month is far too large to keep, and almost
all of it is thousands of kilometres from Galveston Bay -- so each day is
downloaded, streamed through a chunked reader, clipped to the study rectangle
and to Class A, written out as a small Parquet file, and the raw zip is then
deleted.

The run is **resumable**: a day whose Parquet already exists is skipped. An
interrupted download costs one day, not thirty.

Every day writes a manifest row -- URL, byte size, sha256, rows delivered, rows
retained -- which becomes ``data/raw/PROVENANCE.md``. That manifest is what
makes "reproducible" in the README a checkable claim rather than an aspiration.

Usage::

    python -m src.acquire                # whole configured month
    python -m src.acquire --days 1 3     # just days 1-3, for a smoke test
    python -m src.acquire --keep-zips    # keep the raw archives (~10 GB)
"""

from __future__ import annotations

import argparse
import calendar
import csv
import hashlib
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

from .config import (
    AIS_COLUMNS,
    AIS_DTYPES,
    ANCHORAGE_URL,
    BASELINE,
    BULK_URL,
    Config,
    DATA_BOUNDARIES,
    DATA_DAILY,
    DATA_RAW,
)

CHUNK_ROWS = 1_000_000
DOWNLOAD_CHUNK = 1 << 20  # 1 MiB
MANIFEST = DATA_RAW / "manifest.csv"

MANIFEST_FIELDS = [
    "date",
    "url",
    "filename",
    "bytes",
    "sha256",
    "rows_delivered",
    "rows_in_bbox",
    "rows_retained",
    "download_s",
    "process_s",
    "downloaded_utc",
]


def daily_parquet(day: int, cfg: Config) -> Path:
    return DATA_DAILY / f"{cfg.year}_{cfg.month:02d}_{day:02d}.parquet"


def _download(url: str, dest: Path) -> tuple[int, str]:
    """Stream ``url`` to ``dest``, returning (byte count, sha256 hex digest)."""
    digest = hashlib.sha256()
    total = 0
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url, timeout=120) as resp, open(tmp, "wb") as fh:
        while True:
            block = resp.read(DOWNLOAD_CHUNK)
            if not block:
                break
            fh.write(block)
            digest.update(block)
            total += len(block)
    tmp.replace(dest)
    return total, digest.hexdigest()


def _csv_member(zf: zipfile.ZipFile) -> str:
    names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
    if len(names) != 1:
        raise RuntimeError(f"expected exactly one CSV in the archive, found {names}")
    return names[0]


def verify_header(zip_path: Path) -> list[str]:
    """Return the archive's real header row.

    The plan documents a 17-column schema, but the documentation is not the
    data. This reads the actual first line so a schema drift surfaces as a
    clear error here rather than as silently missing columns downstream.
    """
    with zipfile.ZipFile(zip_path) as zf:
        with zf.open(_csv_member(zf)) as fh:
            header = fh.readline().decode("utf-8-sig").strip()
    return header.split(",")


def _clip_day(zip_path: Path, cfg: Config) -> tuple[pd.DataFrame, int, int]:
    """Read the day's CSV in chunks, keeping only Class A rows inside the bbox.

    Returns (retained frame, rows delivered, rows inside bbox before the
    Class A filter). The two counts are kept separate because the bbox clip is
    geographic scoping while the Class A filter is a methodological choice --
    conflating them would hide the cost of the latter.
    """
    header = verify_header(zip_path)
    missing = [c for c in AIS_COLUMNS if c not in header]
    if missing:
        raise RuntimeError(
            f"{zip_path.name}: archive header is missing expected columns {missing}.\n"
            f"  header found: {header}"
        )

    kept: list[pd.DataFrame] = []
    delivered = 0
    in_bbox = 0

    with zipfile.ZipFile(zip_path) as zf:
        with zf.open(_csv_member(zf)) as fh:
            reader = pd.read_csv(
                fh,
                usecols=AIS_COLUMNS,
                dtype=AIS_DTYPES,
                chunksize=CHUNK_ROWS,
                low_memory=False,
            )
            for chunk in reader:
                delivered += len(chunk)

                # Clip first: this discards ~99% of a nationwide day, so every
                # later operation runs on a small frame.
                box = (
                    chunk["LAT"].between(cfg.lat_min, cfg.lat_max)
                    & chunk["LON"].between(cfg.lon_min, cfg.lon_max)
                )
                chunk = chunk[box]
                in_bbox += len(chunk)
                if chunk.empty:
                    continue

                chunk = chunk[chunk["TransceiverClass"] == cfg.transceiver_class]
                if chunk.empty:
                    continue

                # Parsed only on the surviving rows -- datetime parsing over a
                # full nationwide day would dominate the runtime.
                chunk = chunk.copy()
                chunk["BaseDateTime"] = pd.to_datetime(
                    chunk["BaseDateTime"], format="ISO8601", utc=True, errors="coerce"
                )
                kept.append(chunk)

    if not kept:
        return pd.DataFrame(columns=AIS_COLUMNS), delivered, in_bbox
    return pd.concat(kept, ignore_index=True), delivered, in_bbox


def _append_manifest(row: dict) -> None:
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    new = not MANIFEST.exists()
    with open(MANIFEST, "a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=MANIFEST_FIELDS)
        if new:
            writer.writeheader()
        writer.writerow(row)


def acquire_day(day: int, cfg: Config, keep_zip: bool = False) -> Path | None:
    """Download, clip, and store one day. Returns the Parquet path, or None if skipped."""
    out = daily_parquet(day, cfg)
    if out.exists():
        print(f"  {cfg.year}-{cfg.month:02d}-{day:02d}  skip (already have it)")
        return out

    url = BULK_URL.format(year=cfg.year, month=cfg.month, day=day)
    zip_path = DATA_RAW / Path(url).name

    t0 = time.time()
    if zip_path.exists():
        size = zip_path.stat().st_size
        sha = hashlib.sha256(zip_path.read_bytes()).hexdigest()
        dl_s = 0.0
        print(f"  {cfg.year}-{cfg.month:02d}-{day:02d}  zip already on disk ({size/1e6:.0f} MB)")
    else:
        try:
            size, sha = _download(url, zip_path)
        except Exception as exc:  # noqa: BLE001 - one bad day must not kill the run
            print(f"  {cfg.year}-{cfg.month:02d}-{day:02d}  DOWNLOAD FAILED: {exc}")
            return None
        dl_s = time.time() - t0
        print(f"  {cfg.year}-{cfg.month:02d}-{day:02d}  downloaded {size/1e6:.0f} MB in {dl_s:.0f}s")

    t1 = time.time()
    try:
        df, delivered, in_bbox = _clip_day(zip_path, cfg)
    except Exception as exc:  # noqa: BLE001
        print(f"  {cfg.year}-{cfg.month:02d}-{day:02d}  PARSE FAILED: {exc}")
        return None
    proc_s = time.time() - t1

    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)

    print(
        f"  {cfg.year}-{cfg.month:02d}-{day:02d}  "
        f"{delivered:,} delivered -> {in_bbox:,} in bbox -> {len(df):,} Class A "
        f"({proc_s:.0f}s)"
    )

    _append_manifest(
        {
            "date": f"{cfg.year}-{cfg.month:02d}-{day:02d}",
            "url": url,
            "filename": zip_path.name,
            "bytes": size,
            "sha256": sha,
            "rows_delivered": delivered,
            "rows_in_bbox": in_bbox,
            "rows_retained": len(df),
            "download_s": round(dl_s, 1),
            "process_s": round(proc_s, 1),
            "downloaded_utc": pd.Timestamp.now("UTC").isoformat(timespec="seconds"),
        }
    )

    if not keep_zip:
        zip_path.unlink(missing_ok=True)

    return out


def acquire_month(cfg: Config = BASELINE, days: range | None = None,
                  keep_zips: bool = False) -> list[Path]:
    if days is None:
        n = calendar.monthrange(cfg.year, cfg.month)[1]
        days = range(1, n + 1)

    DATA_RAW.mkdir(parents=True, exist_ok=True)
    DATA_DAILY.mkdir(parents=True, exist_ok=True)

    print(f"Acquiring {cfg.year}-{cfg.month:02d}, days {days.start}-{days.stop - 1}")
    print(f"  study area: {cfg.lat_min}-{cfg.lat_max} N, {cfg.lon_min} to {cfg.lon_max} W")
    print(f"  keeping TransceiverClass == {cfg.transceiver_class!r}\n")

    written, failed = [], []
    for day in days:
        path = acquire_day(day, cfg, keep_zip=keep_zips)
        (written if path else failed).append(path if path else day)

    print(f"\n{len(written)} day(s) available in {DATA_DAILY}")
    if failed:
        print(f"FAILED days (re-run to retry): {failed}")
    return written


def acquire_anchorages(force: bool = False) -> Path:
    """Download and unpack the NOAA/BOEM anchorage boundaries.

    Small enough (~2 MB) to commit, and required to reproduce Rule B -- so it
    lives in the repository rather than behind a download step.
    """
    import shutil

    DATA_BOUNDARIES.mkdir(parents=True, exist_ok=True)
    zip_path = DATA_BOUNDARIES / "Anchorage.zip"
    out_dir = DATA_BOUNDARIES / "Anchorage"

    if out_dir.exists() and any(out_dir.iterdir()) and not force:
        print(f"anchorages already present in {out_dir}")
        return out_dir

    size, sha = _download(ANCHORAGE_URL, zip_path)
    print(f"anchorages: {size:,} bytes  sha256={sha[:16]}...")

    if out_dir.exists():
        shutil.rmtree(out_dir)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(out_dir)

    for item in sorted(out_dir.rglob("*")):
        print(f"  {item.relative_to(out_dir)}  {item.stat().st_size:,} bytes")
    return out_dir


def write_provenance(cfg: Config = BASELINE) -> Path:
    """Render PROVENANCE.md from the download manifest.

    Generated rather than hand-written, so it records what was actually
    fetched -- byte sizes, checksums and row counts per file -- instead of what
    someone remembers fetching. This is the difference between a reproducible
    dataset and a claim of one.
    """
    out = DATA_RAW / "PROVENANCE.md"
    if not MANIFEST.exists():
        raise FileNotFoundError(f"{MANIFEST} not found -- run the acquisition first")

    man = pd.read_csv(MANIFEST).drop_duplicates(subset="date", keep="last")
    man = man.sort_values("date")

    total_bytes = int(man["bytes"].sum())
    lines = [
        "# Data provenance",
        "",
        "Generated by `python -m src.acquire --provenance`. Do not edit by hand.",
        "",
        "## Source",
        "",
        "| | |",
        "|---|---|",
        "| Source | NOAA Marine Cadastre, bulk AIS archive |",
        f"| URL pattern | `{BULK_URL}` |",
        f"| Study area | {cfg.lat_min}-{cfg.lat_max} N, {cfg.lon_min} to {cfg.lon_max} W (WGS84) |",
        f"| Period | {cfg.year}-{cfg.month:02d}-01 to "
        f"{cfg.year}-{cfg.month:02d}-{calendar.monthrange(cfg.year, cfg.month)[1]} UTC |",
        f"| Files | {len(man)} daily archives, {total_bytes / 1e9:.2f} GB downloaded |",
        f"| Sampling | 1 position report per vessel per minute (NOAA-applied decimation) |",
        f"| Post-filter | clipped to the study rectangle; `TransceiverClass == '{cfg.transceiver_class}'` |",
        f"| Rows delivered | {int(man['rows_delivered'].sum()):,} (nationwide) |",
        f"| Rows in study area | {int(man['rows_in_bbox'].sum()):,} |",
        f"| Rows retained | {int(man['rows_retained'].sum()):,} |",
        "",
        "The raw daily archives are deleted after clipping: they total roughly "
        "10 GB and every row outside Galveston Bay is discarded on the way in. "
        "They are re-obtainable at any time from the URLs below, and the SHA-256 "
        "column lets a reviewer confirm they received the same bytes.",
        "",
        "## Anchorage boundaries",
        "",
        "| | |",
        "|---|---|",
        f"| URL | `{ANCHORAGE_URL}` |",
        "| Format | GeoPackage (`Anchorage.gpkg`), EPSG:4269 (NAD83) |",
        "| Committed | yes, ~2 MB, required to reproduce Rule B |",
        "",
        "## Daily archives",
        "",
        "| Date | Bytes | SHA-256 | Delivered | In bbox | Retained |",
        "|---|---:|---|---:|---:|---:|",
    ]
    for _, r in man.iterrows():
        lines.append(
            f"| {r['date']} | {int(r['bytes']):,} | `{str(r['sha256'])[:16]}...` | "
            f"{int(r['rows_delivered']):,} | {int(r['rows_in_bbox']):,} | "
            f"{int(r['rows_retained']):,} |"
        )

    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out}")
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--days", nargs=2, type=int, metavar=("FIRST", "LAST"),
                   help="inclusive day range, e.g. --days 1 3")
    p.add_argument("--keep-zips", action="store_true",
                   help="keep the raw daily archives (~10 GB for a month)")
    p.add_argument("--anchorages", action="store_true",
                   help="download the anchorage boundaries and exit")
    p.add_argument("--provenance", action="store_true",
                   help="regenerate PROVENANCE.md from the manifest and exit")
    args = p.parse_args(argv)

    if args.anchorages:
        acquire_anchorages()
        return 0

    if args.provenance:
        write_provenance(BASELINE)
        return 0

    days = range(args.days[0], args.days[1] + 1) if args.days else None
    written = acquire_month(BASELINE, days=days, keep_zips=args.keep_zips)
    return 0 if written else 1


if __name__ == "__main__":
    sys.exit(main())
