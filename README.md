# Candidate anomaly detection in the Houston Ship Channel

A reproducible, rule-based pipeline that reconstructs vessel trajectories from one month of public AIS
data across Galveston Bay and the Houston Ship Channel, and flags candidate anomalies in three
physically interpretable categories — without pretending it has ground truth.

![Candidate events across Galveston Bay and the Houston Ship Channel](reports/figures/hero.png)

> **Status: work in progress.** The pipeline runs end to end and the numbers below are real output.
> Validation (threshold sensitivity, synthetic injection, manual review) and the full README are not
> yet done — see [Current status](#current-status). Nothing here is a final result.

## What this is

One month of public AIS (January 2023, 14,358,527 Class A position reports from 1,680 vessels) is
reconstructed into per-vessel trajectories, and three transparent rules flag events worth a human
look: transmission gaps by vessels under way, sustained loitering outside federally designated
anchorages, and physically implausible motion between consecutive reports.

**Every output is a candidate event** — an occurrence that satisfied a stated, explicitly-thresholded
rule. The dataset carries no labels indicating which behaviours were actually anomalous, and no
incident register exists to join against. Nothing here establishes that a detected event was genuinely
unusual, let alone intentional.

## What this is not

- **Not** a detector of smuggling, sanctions evasion, spoofing, or any criminal activity. No detection
  here is evidence of intent.
- **Not** real-time or operational. It is a retrospective batch analysis of an archived month.
- **Not** validated against confirmed incidents, because no such labels exist for this dataset.
- **Not** generalizable as-is to other waterways — thresholds are tuned to one bay's traffic and
  geography.
- **Not** machine learning. That is a deliberate methodological choice, defended below, not a
  limitation.

## Results so far

4,288 candidate events across 700 distinct vessels, from 14.36 M position reports covering 1,680
vessels.

| Rule | Candidates | Distinct MMSI | review_first | review | low |
|---|---:|---:|---:|---:|---:|
| A · transmission gaps | 506 | 298 | 46 | 229 | 231 |
| B · loitering outside anchorages | 1,274 | 181 | 536 | 422 | 316 |
| C1 · implied speed over ceiling | 1,815 | 461 | 276 | 89 | 1,450 |
| C2 · implied speed contradicts report | 693 | 212 | 258 | 138 | 297 |
| C3 · implausible turn rate | 0 | 0 | — | — | — |

Reproduce with `python -m src.pipeline`; every figure comes from
[`notebooks/analysis.ipynb`](notebooks/analysis.ipynb).

### Three findings that came out of building it

**The berth problem is real, and the empirical mask is what solves it.** The Ship Channel is lined
with terminals, and moored vessels sit still for hours outside anchorage polygons. Rule B's exclusion
funnel:

| Stage | Runs surviving |
|---|---:|
| Low-speed stationary runs | 171,716 |
| ≥ 60 min, ≤ 500 m extent, ≤ 48 h | 30,743 |
| after `Status != moored` | 22,238 |
| after anchorage polygons + 500 m buffer | 20,533 |
| **after empirical berth mask** | **1,274** |

The berth mask — grid the bay into 200 m cells, count *distinct* vessels that were stationary in each,
mask the busy ones — removed 19,259 events, 94% of what survived every other exclusion. It needs no
external file and catches exactly what the self-reported status filter misses.

**Most Rule A candidates look like receiver coverage, not vessel behaviour.** 429 of 506 (85%) fall in
a 30-minute window where five or more vessels went quiet together. A shore-station outage is
indistinguishable from a vessel going dark using AIS alone, so these are flagged and reported rather
than deleted.

**Rule C3's threshold cannot fire, and that is arithmetic rather than bad luck.** A signed course delta
is bounded at ±180°, so the largest turn rate this archive can *represent* over Δt seconds is 180/Δt
°/s. At the documented one-point-per-minute sampling that ceiling is **3 °/s**, far below the
configured 20 °/s. C3 is kept, implemented, and reported at zero: a rule that provably cannot fire is
more informative than one quietly deleted.

## Data

| | |
|---|---|
| Source | NOAA Marine Cadastre [bulk AIS archive](https://coast.noaa.gov/htdata/CMSP/AISDataHandler/) |
| Period | 2023-01-01 to 2023-01-31 UTC |
| Study area | 29.15–29.80 N, −95.35 to −94.55 W (WGS84) |
| Volume | 242.8 M rows nationwide → 15.5 M in study area → 14.36 M Class A retained |
| Sampling | 1 position report per vessel per minute (NOAA-applied decimation) |
| Anchorages | [NOAA/BOEM Anchorage dataset](https://marinecadastre.gov/downloads/data/mc/Anchorage.zip), GeoPackage, EPSG:4269 |

Full provenance — per-file URL, byte size, SHA-256, and row counts — is generated from the download
manifest in [`data/raw/PROVENANCE.md`](data/raw/PROVENANCE.md).

The project uses the **bulk archive** rather than the AccessAIS custom-extract tool. AccessAIS requires
a human at a web form and returns an emailed link that expires after 14 days; the bulk archive is a
plain HTTP GET, so a reviewer re-acquires the data with one command. The cost is ~9.5 GB of downloads,
which `acquire.py` clips to the study rectangle day by day and then deletes.

Measured ping interval is a **median of 70 s**, close to but not exactly the documented 60 s.

## Method

```
Daily bulk archives  ──▶ clip to bbox + Class A ──▶ per-day Parquet
                                                        │
                                    concatenate ────────┘
                                         │
                     8 ordered filters, counted ──▶ drop-reason table
                                         │
              per-MMSI trajectories: Δt, Δdist, implied speed, signed Δcourse
                                         │
              ┌──────────────────────────┼──────────────────────────┐
           Rule A                     Rule B                     Rule C
        (gaps)              (loitering, berth mask)         (C1 · C2 · C3)
              └──────────────────────────┼──────────────────────────┘
                                         │
                 unified candidate table: evidence + explanation per row
                                         │
                          Folium map  +  counts  +  hero PNG
```

Distances use a vectorised haversine over WGS84 degrees — no projection anywhere. Over a 60 km bay the
great-circle error is centimetres, far below AIS positional noise, and avoiding a projected CRS avoids
the entire GDAL/PROJ stack. The anchorage GeoPackage is read with stdlib `sqlite3` plus shapely WKB for
the same reason.

## Thresholds

Every threshold lives in [`src/config.py`](src/config.py) with its rationale, and is labelled
**physical** (follows from vessel dynamics, regulation, or a documented property of the data),
**empirical** (derived from the data), or **heuristic** (a defensible choice that could have been made
differently). That distinction is the intellectual centre of the project and is never blurred — the
full table is printed by the notebook and belongs in this README before it is finished.

## Reproduce

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows;  source .venv/bin/activate elsewhere
pip install -r requirements.txt

python -m src.acquire --anchorages   # ~2 MB boundaries
python -m src.acquire                # ~9.5 GB, ~25 min, resumable
python -m src.acquire --provenance   # regenerate PROVENANCE.md
python -m src.ingest --rebuild       # daily Parquet -> one interim file
python -m src.pipeline               # -> data/processed/detections.csv
python -m src.viz                    # -> docs/index.html + reports/figures/hero.png
pytest                               # geometry and trajectory tests
```

Acquisition is resumable: a day whose Parquet already exists is skipped, so an interrupted run costs
one day rather than thirty.

## Why rules and not machine learning

With no labels, a supervised model has nothing to learn from, and an unsupervised one produces scores
that could not be validated or explained. A rule that says a vessel covered 1.8 km in 47 seconds is
checkable by hand. An anomaly score of 0.93 is not.

## Current status

Complete:

- [x] Reproducible acquisition, clipping, and provenance
- [x] Cleaning with a drop-reason table whose counts balance exactly
- [x] Trajectory reconstruction; haversine and Δcourse wraparound unit-tested
- [x] Rules A, B, C1, C2, C3 emitting one common schema with evidence and explanations
- [x] Categorical review priority
- [x] End-to-end notebook, `detections.csv`, interactive map, hero image
- [x] One detection per rule verified by hand against the raw data

Not yet done:

- [ ] Threshold sensitivity analysis (strict / baseline / permissive)
- [ ] Synthetic anomaly injection and recovery rate
- [ ] Manual review of a random sample of 20 detections
- [ ] Publishing the map to GitHub Pages
- [ ] The full 12-section README, including the complete threshold and limitations tables
- [ ] Clean-room reproduction from a fresh clone

## Limitations

Known and stated up front; this list grows as the validation work lands.

- **No ground truth exists.** Nothing here can establish that a candidate event was genuinely
  anomalous. There is no accuracy figure, no false-positive rate, and no precision or recall anywhere
  in this project, because those require labels that do not exist.
- **Receiver coverage is unknown.** 85% of Rule A candidates coincide with multi-vessel silence,
  which cannot be separated from vessel behaviour using AIS alone.
- **Turn rate is unobservable** at one-minute sampling — see the C3 finding above.
- **MMSI is an imperfect vessel identity.** It can be reassigned, misconfigured, or transmitted by two
  vessels at once; the last produces apparent teleports, which is why Rule C ignores intervals under
  10 seconds.
- **Self-reported fields are unreliable.** Navigation status is set by the crew and frequently stale —
  one 246-hour stationary period was reported as "under way using engine".
- **Single month, single bay, one set of thresholds.** Nothing here generalises without retuning.
- **NAD83 anchorages are treated as WGS84**, a 1–2 m difference, well below AIS noise.
