"""Folium map of the candidate events.

The map has one job: a stranger who looks at it for **three seconds** should
come away knowing *where* the candidates are, *what kinds* they are, and
*which ones matter*.

Design constraints that follow from that:

* **CartoDB Positron basemap** -- pale and low-contrast, so the data carries
  all the colour.
* **Colour by rule, size by priority.** Two encodings, no more.
* **Only involved tracks.** The trajectories of vessels with a detection, thin
  and semi-transparent. Never the full 14 M pings: a map that takes 20 seconds
  to load is worse than no map, because the reviewer closes the tab.
* **Popups carry the evidence verbatim.** The ``explanation`` string renders
  directly, so the map explains itself without a legend lookup.
* **Per-rule layer control**, which is what makes it explorable rather than a
  picture.

Two outputs are produced, because GitHub renders neither an HTML file in a
repository nor a Folium map in a README:

``docs/index.html``
    the live map, for GitHub Pages
``reports/figures/hero.png``
    a static image for the README -- the single most-viewed artefact in the
    project
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import folium
import pandas as pd

from .config import BASELINE, Config, DETECTIONS_CSV, DOCS, FIGURES
from .geo import load_anchorages, study_rectangle
from .priority import LOW, REVIEW, REVIEW_FIRST

RULE_COLOURS = {
    "A": "#2E7DA8",   # gaps        -- blue
    "B": "#C41E7F",   # loitering   -- magenta
    "C1": "#C77A0A",  # speed       -- amber
    "C2": "#8A5A00",  # mismatch    -- dark amber
    "C3": "#6B6B6B",  # turn rate   -- grey
}

RULE_LABELS = {
    "A": "A - transmission gaps",
    "B": "B - loitering outside anchorages",
    "C1": "C1 - implied speed over ceiling",
    "C2": "C2 - implied speed contradicts report",
    "C3": "C3 - implausible turn rate",
}

PRIORITY_RADIUS = {REVIEW_FIRST: 8, REVIEW: 5, LOW: 3}


def _evidence_text(ev) -> str:
    if not isinstance(ev, dict):
        return ""
    return " | ".join(f"{k}={v}" for k, v in ev.items())


def _features(sub: pd.DataFrame) -> dict:
    """One rule's detections as a GeoJSON FeatureCollection.

    Emitting the layer as data rather than as one CircleMarker per row is what
    keeps the page small enough to open quickly: per-marker objects generate
    several kilobytes of JavaScript each, which for a few thousand detections
    is the difference between a 14 MB page and a 2 MB one.
    """
    feats = []
    for _, row in sub.iterrows():
        t = pd.Timestamp(row["t_start"])
        local = t.tz_convert("America/Chicago") if t.tzinfo else t
        flags = row["benign_flags"]
        flags = flags if isinstance(flags, list) else [str(flags)]

        feats.append({
            "type": "Feature",
            "geometry": {"type": "Point",
                         "coordinates": [float(row["lon"]), float(row["lat"])]},
            "properties": {
                "id": row["anomaly_id"],
                "rule": RULE_LABELS.get(row["rule"], row["rule"]),
                "vessel": (f"MMSI {row['mmsi']} - "
                           f"{row.get('vessel_name') or '(no name reported)'} "
                           f"({row['vessel_type_lbl']})"),
                "when": f"{t:%Y-%m-%d %H:%M} UTC / {local:%H:%M} local",
                "what": row["explanation"],
                "evidence": _evidence_text(row["evidence"]),
                "priority": row["priority"],
                "flags": ", ".join(flags),
                "note": ("Candidate event satisfying a stated rule. "
                         "Not evidence of intent."),
                "_r": PRIORITY_RADIUS.get(row["priority"], 3),
                "_o": 0.3 if row["priority"] == LOW else 0.55,
            },
        })
    return {"type": "FeatureCollection", "features": feats}


def _add_anchorages(fmap: folium.Map, cfg: Config) -> None:
    """Anchorage polygons -- the interpretive key to Rule B."""
    layer = folium.FeatureGroup(name="Designated anchorages", show=True)
    for feat in load_anchorages(cfg):
        geom = feat["geometry"]
        label = feat.get("anchorageName") or "Anchorage"
        cfr = feat.get("codeFederalRegulations") or ""
        folium.GeoJson(
            geom.__geo_interface__,
            style_function=lambda _: {
                "fillColor": "#1F7A5C",
                "color": "#1F7A5C",
                "weight": 1.2,
                "fillOpacity": 0.12,
            },
            tooltip=f"{label}{f' ({cfr})' if cfr else ''}",
        ).add_to(layer)
    layer.add_to(fmap)


def _add_study_area(fmap: folium.Map, cfg: Config) -> None:
    folium.GeoJson(
        study_rectangle(cfg).__geo_interface__,
        name="Study area",
        style_function=lambda _: {
            "fill": False,
            "color": "#5B7583",
            "weight": 1.5,
            "dashArray": "6,6",
        },
    ).add_to(fmap)


# A vessel can contribute tens of thousands of pings over a month. Drawing them
# all is what turns a 3 MB page into a 26 MB one, for a polyline that looks
# identical at any zoom a reviewer will use.
MAX_TRACK_POINTS = 400
COORD_DP = 5  # ~1 m at this latitude, below AIS positional noise


def _add_tracks(fmap: folium.Map, tracks: pd.DataFrame,
                detections: pd.DataFrame, max_vessels: int = 40) -> None:
    """Trajectories of vessels that have a detection, and only those.

    Decimated and coordinate-rounded: the point of this layer is to show where a
    flagged vessel went, not to reproduce its position record.
    """
    if tracks is None or tracks.empty or detections.empty:
        return

    # Prefer the vessels a reviewer will actually open first.
    ranked = (
        detections[detections["priority"] == REVIEW_FIRST]["mmsi"].tolist()
        + detections["mmsi"].tolist()
    )
    seen, chosen = set(), []
    for m in ranked:
        if m not in seen:
            seen.add(m)
            chosen.append(m)
        if len(chosen) >= max_vessels:
            break

    layer = folium.FeatureGroup(name=f"Tracks of involved vessels ({len(chosen)})",
                                show=False)
    involved = tracks[tracks["MMSI"].isin(chosen)]
    for mmsi, g in involved.groupby("MMSI", sort=False):
        g = g.sort_values("BaseDateTime")
        n = len(g)
        if n < 2:
            continue
        step = max(1, n // MAX_TRACK_POINTS)
        g = g.iloc[::step]
        pts = [
            [round(float(a), COORD_DP), round(float(b), COORD_DP)]
            for a, b in zip(g["LAT"], g["LON"])
        ]
        folium.PolyLine(
            pts, color="#31505E", weight=1.2, opacity=0.35,
            tooltip=f"MMSI {mmsi} ({n:,} pings, drawn every {step})",
        ).add_to(layer)
    layer.add_to(fmap)


def build_map(detections: pd.DataFrame, cfg: Config = BASELINE,
              tracks: pd.DataFrame | None = None) -> folium.Map:
    """Assemble the full map."""
    centre = [(cfg.lat_min + cfg.lat_max) / 2, (cfg.lon_min + cfg.lon_max) / 2]
    fmap = folium.Map(location=centre, zoom_start=10, tiles="CartoDB positron",
                      control_scale=True)

    _add_study_area(fmap, cfg)
    _add_anchorages(fmap, cfg)

    popup_fields = ["id", "rule", "vessel", "when", "what", "evidence",
                    "priority", "flags", "note"]
    popup_aliases = ["", "rule", "vessel", "time", "", "evidence",
                     "priority", "benign flags", ""]

    for rule in ["A", "B", "C1", "C2", "C3"]:
        sub = detections[detections["rule"] == rule]
        if sub.empty:
            continue

        layer = folium.FeatureGroup(
            name=f"{RULE_LABELS[rule]} ({len(sub):,})", show=True
        )
        colour = RULE_COLOURS[rule]

        folium.GeoJson(
            _features(sub),
            marker=folium.CircleMarker(
                radius=4, weight=1.4, color=colour,
                fill=True, fill_color=colour, fill_opacity=0.5,
            ),
            style_function=lambda f: {
                "radius": f["properties"]["_r"],
                "fillOpacity": f["properties"]["_o"],
            },
            popup=folium.GeoJsonPopup(
                fields=popup_fields, aliases=popup_aliases, max_width=360
            ),
            tooltip=folium.GeoJsonTooltip(fields=["id", "priority"], aliases=["", ""]),
            embed=True,
        ).add_to(layer)

        layer.add_to(fmap)

    _add_tracks(fmap, tracks, detections)
    folium.LayerControl(collapsed=False).add_to(fmap)
    _add_legend(fmap, detections, cfg)
    return fmap


def _add_legend(fmap: folium.Map, detections: pd.DataFrame, cfg: Config) -> None:
    swatches = "".join(
        f"<div style='margin:2px 0'><span style='display:inline-block;width:10px;"
        f"height:10px;border-radius:50%;background:{RULE_COLOURS[r]};"
        f"margin-right:6px'></span>{RULE_LABELS[r]} "
        f"<b>{int((detections['rule'] == r).sum()):,}</b></div>"
        for r in ["A", "B", "C1", "C2", "C3"]
        if (detections["rule"] == r).any()
    )
    html = f"""
    <div style="position:fixed;bottom:22px;left:22px;z-index:9999;
                background:rgba(255,255,255,.94);border:1px solid #CFDEE0;
                border-radius:4px;padding:10px 12px;
                font:12px system-ui,-apple-system,sans-serif;max-width:320px;
                box-shadow:0 2px 10px rgba(15,37,48,.15)">
      <div style="font-weight:600;margin-bottom:4px">
        Candidate events &middot; {len(detections):,}
      </div>
      <div style="color:#5B7583;margin-bottom:6px">
        Houston Ship Channel &amp; Galveston Bay, {cfg.year}-{cfg.month:02d}
      </div>
      {swatches}
      <div style="margin-top:6px;color:#5B7583">
        Marker size = review priority. Config <code>{cfg.config_hash}</code>.
      </div>
      <div style="margin-top:6px;color:#8A9BA5;font-size:11px">
        Candidate events satisfying transparent rules. No ground truth exists
        for this dataset; nothing here is evidence of intent or wrongdoing.
      </div>
    </div>
    """
    fmap.get_root().html.add_child(folium.Element(html))


def write_hero(detections: pd.DataFrame, tracks: pd.DataFrame,
               cfg: Config = BASELINE, path: Path | None = None) -> Path:
    """Static overview image for the README, and the geographic sanity check.

    Traffic density is drawn underneath as a 2-D histogram of every retained
    ping. That layer doubles as the check the plan calls for on Day 3: if the
    study rectangle or the lat/lon order were wrong, the shape here would not
    be Galveston Bay, and the error would be obvious at a glance rather than
    surfacing eight days later as detections on dry land.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    from matplotlib.lines import Line2D

    path = path or (FIGURES / "hero.png")
    path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(12, 9.5), dpi=110)
    fig.patch.set_facecolor("white")

    # Traffic density: every retained ping, log-scaled so the channel and the
    # berths do not wash out the open bay.
    ax.hist2d(
        tracks["LON"], tracks["LAT"], bins=(600, 600),
        range=[[cfg.lon_min, cfg.lon_max], [cfg.lat_min, cfg.lat_max]],
        norm=LogNorm(), cmap="Blues", cmin=1,
    )

    # Designated anchorages.
    for feat in load_anchorages(cfg):
        geom = feat["geometry"]
        polys = geom.geoms if geom.geom_type.startswith("Multi") else [geom]
        for poly in polys:
            xs, ys = poly.exterior.xy
            ax.fill(xs, ys, facecolor="#1F7A5C", alpha=0.16, zorder=2)
            ax.plot(xs, ys, color="#1F7A5C", lw=0.9, zorder=3)

    # Candidates, largest priority drawn last so it sits on top.
    order = {LOW: 0, REVIEW: 1, REVIEW_FIRST: 2}
    det = detections.assign(_z=detections["priority"].map(order).fillna(0))
    det = det.sort_values("_z")
    for rule in ["A", "B", "C1", "C2", "C3"]:
        sub = det[det["rule"] == rule]
        if sub.empty:
            continue
        ax.scatter(
            sub["lon"], sub["lat"],
            s=[PRIORITY_RADIUS.get(p, 3) ** 1.7 for p in sub["priority"]],
            c=RULE_COLOURS[rule], alpha=0.65, linewidths=0.4,
            edgecolors="white", zorder=4,
        )

    ax.set_xlim(cfg.lon_min, cfg.lon_max)
    ax.set_ylim(cfg.lat_min, cfg.lat_max)
    # A degree of longitude is only cos(lat) as wide as a degree of latitude,
    # so without this the bay is stretched east-west and distances read wrong.
    import numpy as np
    mid_lat = (cfg.lat_min + cfg.lat_max) / 2.0
    ax.set_aspect(1.0 / np.cos(np.radians(mid_lat)))
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title(
        f"Candidate events, Houston Ship Channel and Galveston Bay - "
        f"{cfg.year}-{cfg.month:02d}\n"
        f"{len(detections):,} candidate events from {len(tracks):,} AIS position "
        f"reports. Background: traffic density (log scale).",
        fontsize=11, loc="left",
    )

    handles = [
        Line2D([], [], marker="o", ls="", color=RULE_COLOURS[r],
               label=f"{RULE_LABELS[r]}  ({int((detections['rule'] == r).sum()):,})")
        for r in ["A", "B", "C1", "C2", "C3"]
        if (detections["rule"] == r).any()
    ]
    handles.append(Line2D([], [], color="#1F7A5C", lw=1.2,
                          label="Designated anchorages"))
    ax.legend(handles=handles, loc="lower left", fontsize=9, framealpha=0.92)

    ax.text(
        0.995, 0.005,
        "Candidate events satisfying transparent rules. No ground truth exists "
        "for this dataset;\nnothing shown is evidence of intent or wrongdoing.",
        transform=ax.transAxes, ha="right", va="bottom",
        fontsize=8, color="#5B7583",
    )

    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path} ({path.stat().st_size / 1e6:.2f} MB)")
    return path


def write_berth_mask(tracks: pd.DataFrame, cfg: Config = BASELINE,
                     path: Path | None = None) -> Path:
    """Plot the empirical berth mask over traffic density.

    This is a correctness check, not decoration. The mask is supposed to mark
    infrastructure -- terminals, docks, lay-up berths -- so it should trace the
    shoreline. If it covered open water, the distinct-vessel threshold would be
    picking up anchorage waiting areas or plain traffic, and Rule B would be
    excluding real behaviour rather than berths.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.colors import LogNorm

    from .geo import M_PER_DEG_LAT, m_per_deg_lon
    from .rules.loitering import berth_mask

    path = path or (FIGURES / "berth_mask.png")
    path.parent.mkdir(parents=True, exist_ok=True)

    mask = berth_mask(tracks, cfg)
    mid_lat = (cfg.lat_min + cfg.lat_max) / 2.0
    dlat = cfg.berth_grid_m / M_PER_DEG_LAT
    dlon = cfg.berth_grid_m / m_per_deg_lon(mid_lat)

    fig, ax = plt.subplots(figsize=(12, 9.5), dpi=110)
    ax.hist2d(
        tracks["LON"], tracks["LAT"], bins=(600, 600),
        range=[[cfg.lon_min, cfg.lon_max], [cfg.lat_min, cfg.lat_max]],
        norm=LogNorm(), cmap="Blues", cmin=1,
    )
    sc = ax.scatter(
        (mask["cell_lon"] + 0.5) * dlon, (mask["cell_lat"] + 0.5) * dlat,
        s=7, c=mask["n_distinct_mmsi"], cmap="Reds", norm=LogNorm(),
        alpha=0.85, linewidths=0,
    )
    fig.colorbar(sc, ax=ax, label="distinct vessels stationary in cell")

    ax.set_xlim(cfg.lon_min, cfg.lon_max)
    ax.set_ylim(cfg.lat_min, cfg.lat_max)
    ax.set_aspect(1.0 / np.cos(np.radians(mid_lat)))
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title(
        f"Empirical berth mask: {len(mask):,} cells at >= "
        f"{cfg.berth_min_distinct_mmsi} distinct vessels, "
        f"{cfg.berth_grid_m:g} m grid\n"
        f"Background: traffic density (log). The mask should trace shoreline "
        f"terminals, not open water.",
        fontsize=11, loc="left",
    )
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path} ({len(mask):,} masked cells)")
    return path


def write_outputs(detections: pd.DataFrame, cfg: Config = BASELINE,
                  tracks: pd.DataFrame | None = None) -> Path:
    """Write the Pages map. Returns the path to ``docs/index.html``."""
    fmap = build_map(detections, cfg, tracks)
    DOCS.mkdir(parents=True, exist_ok=True)
    out = DOCS / "index.html"
    fmap.save(str(out))
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")
    return out


def main(argv: list[str] | None = None) -> int:
    from . import ingest, schema

    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--detections", default=str(DETECTIONS_CSV))
    p.add_argument("--no-hero", action="store_true",
                   help="skip the static PNG (it needs the full ping set)")
    p.add_argument("--no-tracks", action="store_true",
                   help="skip vessel tracks on the interactive map")
    args = p.parse_args(argv)

    det = schema.read_csv(Path(args.detections))
    print(f"{len(det):,} detections loaded")

    tracks = None
    if not (args.no_hero and args.no_tracks):
        tracks = ingest.load(BASELINE)

    write_outputs(det, BASELINE, None if args.no_tracks else tracks)
    if not args.no_hero:
        write_hero(det, tracks, BASELINE)
    return 0


if __name__ == "__main__":
    sys.exit(main())
