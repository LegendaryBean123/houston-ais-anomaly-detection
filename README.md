# Candidate anomaly detection in the Houston Ship Channel

A reproducible, rule-based pipeline that reconstructs vessel trajectories from one month of public AIS
data across Galveston Bay and the Houston Ship Channel, and flags candidate anomalies in three
physically interpretable categories — without pretending it has ground truth.

![Candidate events across Galveston Bay and the Houston Ship Channel](reports/figures/hero.png)

**▶ [Explore the interactive map](([https://legendarybean123.github.io/houston-ais-anomaly-detection/]))** — toggle rules independently, click any marker for
the numeric evidence behind it. (Live once GitHub Pages is enabled: Settings → Pages → Deploy from
branch → main → /docs.)

---

## 1. What this is

One month of public AIS — January 2023, **14,358,527 Class A position reports from 1,680 vessels** —
reconstructed into per-vessel trajectories, with three transparent rules flagging events worth a human
look: transmission gaps by vessels under way, sustained loitering outside federally designated
anchorages, and physically implausible motion between consecutive reports.

**The research question.** Can a small set of physically interpretable, explicitly-thresholded rules
identify a reviewable set of candidate anomalous vessel behaviours from AIS trajectories, without
labelled ground truth?

**Every output is a candidate event** — an occurrence that satisfied a stated rule. The archive carries
no labels indicating which behaviours were actually anomalous, and no incident register exists to join
against. Nothing here establishes that a detected event was genuinely unusual, let alone intentional.

### What this is not

- **Not** a detector of smuggling, sanctions evasion, spoofing, or any criminal activity. No detection
  here is evidence of intent.
- **Not** real-time or operational — this is a retrospective batch analysis of an archived month.
- **Not** validated against confirmed incidents, because no such labels exist for this dataset.
- **Not** generalizable as-is; thresholds are tuned to one bay's traffic and geography.
- **Not** machine learning. A deliberate methodological choice, defended in §10, not a limitation.

The words "suspicious", "dark ship", "spoofing" and "anomalous vessel" are never used unqualified about
this project's output. Where they appear above, it is to state a non-goal or to name what is being
avoided; "anomalous" appears in the research question only behind "candidate", which is the word doing
the work.

That discipline is enforced in code rather than left to convention: `schema.check_language` raises on
that vocabulary at construction time, so an overclaiming explanation string cannot reach the output at
all. All 4,288 explanations in `detections.csv` pass it.

---

## 2. Key results

**4,288 candidate events across 700 distinct vessels**, from 14.36 M position reports covering 1,680
vessels. Config hash `4ca07b`.

| Rule | Candidates | Distinct MMSI | review_first | review | low |
|---|---:|---:|---:|---:|---:|
| A · transmission gaps | 506 | 298 | 46 | 229 | 231 |
| B · loitering outside anchorages | 1,274 | 181 | 536 | 422 | 316 |
| C1 · implied speed over ceiling | 1,815 | 461 | 276 | 89 | 1,450 |
| C2 · implied speed contradicts report | 693 | 212 | 258 | 138 | 297 |
| C3 · implausible turn rate | 0 | 0 | — | — | — |
| **Total** | **4,288** | **700** | **1,116** | **878** | **2,294** |

Towing vessels account for 2,232 candidates — unsurprising, since VesselType 31 is 59% of all pings in
this waterway.

### Three findings that came out of building it

#### 1 · The berth problem is real, and the empirical mask is what solves it

The Ship Channel is lined with terminals, and moored vessels sit still for hours outside anchorage
polygons. This was identified in advance as the highest-severity risk to Rule B. It was:

| Stage | Runs surviving |
|---|---:|
| Low-speed stationary runs | 171,716 |
| ≥ 60 min, ≤ 500 m extent, ≤ 48 h | 30,743 |
| after `Status != moored` | 22,238 |
| after anchorage polygons + 500 m buffer | 20,533 |
| **after empirical berth mask** | **1,274** |

The berth mask — grid the bay into 200 m cells, count *distinct* vessels stationary in each, mask the
busy ones — removed **19,259 events, 94%** of everything that survived the other three defences. It
requires no external file and catches precisely what the self-reported status filter misses.

![Empirical berth mask over traffic density](reports/figures/berth_mask.png)

The mask concentrates on the Turning Basin terminal complex, Bayport, Barbours Cut, the Texas City
docks and the Galveston waterfront, and leaves open bay water alone. It also correctly leaves the
offshore anchorage area unmasked: vessels anchor there at scattered positions rather than repeatedly in
the same 200 m cell, which is exactly the distinction a distinct-vessel count is built to draw.

#### 2 · Most Rule A candidates look like receiver coverage, not vessel behaviour

**429 of 506 (85%)** fall in a 30-minute window where five or more vessels went quiet together. A
shore-station outage is indistinguishable from a vessel going dark using AIS alone, so these are
flagged and reported rather than silently deleted. This is the single most important caveat on Rule A,
and it is machine-generated from the data rather than an authorial hedge.

#### 3 · Rule C3's threshold cannot fire, and that is arithmetic

A signed course delta is bounded at ±180°, so the largest turn rate this archive can *represent* over
Δt seconds is 180/Δt °/s:

| Interval | Max representable turn rate |
|---|---:|
| 60 s (nominal sampling) | 3 °/s |
| 10 s (rule's minimum interval) | 18 °/s |
| **Configured threshold** | **20 °/s** |

C3 is unsatisfiable for any interval above 9 seconds, and 9 seconds is far below the sampling rate. It
is kept, implemented, and reported at zero — a rule that provably cannot fire is more informative than
one quietly deleted. The only way to make it fire is to admit sub-second intervals, which are duplicate
or MMSI-collision artefacts rather than manoeuvres.

---

## 3. Data

| | |
|---|---|
| Source | NOAA Marine Cadastre [bulk AIS archive](https://coast.noaa.gov/htdata/CMSP/AISDataHandler/) |
| Period | 2023-01-01 to 2023-01-31 UTC |
| Study area | 29.15–29.80 N, −95.35 to −94.55 W (WGS84) |
| Volume | 242,786,178 rows nationwide → 15,527,720 in study area → 14,358,527 Class A retained |
| Download | 31 daily archives, 9.51 GB |
| Sampling | 1 position report per vessel per minute (NOAA-applied decimation) |
| Schema | Verified against the actual CSV header, not assumed from documentation |
| Anchorages | [NOAA/BOEM Anchorage dataset](https://marinecadastre.gov/downloads/data/mc/Anchorage.zip) — GeoPackage, EPSG:4269, 679 features |

Full provenance — per-file URL, byte size, SHA-256 and row counts — is generated from the download
manifest into [`data/raw/PROVENANCE.md`](data/raw/PROVENANCE.md). It is generated rather than written
by hand, so it records what was actually fetched.

### Why the bulk archive and not AccessAIS

The project plan called for AccessAIS, the map-driven custom-extract tool. That requires a human at a
web form and returns an emailed link expiring after 14 days or 5 accesses. The bulk archive is a plain
HTTP GET, so a reviewer re-acquires the data with one command instead of a form-filling recipe — which
makes "reproducible" a checkable claim rather than an aspiration.

The cost is ~9.5 GB of downloads, which `acquire.py` clips to the study rectangle day by day and then
deletes, leaving 190 MB on disk. The consequence is that the window is January **2023**: the bulk
archive serves 2023 in full, while 2024 is partial and 2025 is not published.

### Cleaning

Eight filters in a fixed order, each with a named counter. Nothing is dropped silently, and `clean.py`
asserts that retained rows plus every drop equal the input exactly — a miscount fails loudly there
rather than quietly changing a headline number here.

| # | Filter | Rows dropped |
|---|---|---:|
| 1 | null MMSI / BaseDateTime / LAT / LON | 0 |
| 2 | LAT outside ±90 or LON outside ±180 | 0 |
| 3 | outside study rectangle | 0 |
| 4 | `TransceiverClass != 'A'` | 0 |
| 5 | MMSI not 9 digits, or MID outside 201–775 | 14 |
| 6 | duplicate `(MMSI, BaseDateTime)` | 340 |
| | **Retained** | **14,358,173** |

Steps 3 and 4 drop exactly zero because acquisition already clipped on the way in. That they drop
*exactly* zero is the check that the clip worked.

Two further steps are **coercions, not drops** — the AIS "not available" sentinels blank a value while
keeping the row, so a vessel with no speed report still contributes its position:

| Field | Sentinel | Values set to NaN |
|---|---|---:|
| SOG | ≥ 102.3 | 5,518 |
| COG | ≥ 360 | 1,059,986 |

Both sentinels were **confirmed empirically** before being relied on: the observed SOG maximum is
exactly 102.3 and the COG maximum is 360.8. The COG sentinel affects 7.4% of rows.

### Sampling reality

The archive is documented at one point per vessel per minute. The **measured median interval is 70 s**,
not 60 s. Thresholds that reason about sampling use the documented figure; the discrepancy is recorded
here rather than smoothed over.

---

## 4. Method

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
                   Folium map  +  counts  +  sensitivity  +  injection
```

**Trajectories.** Sort once by `(MMSI, BaseDateTime)`, then every derived column comes from `.shift()`
within group: Δt, haversine Δdistance, implied speed, and a *signed* course delta wrapped to ±180°. A
track is a maximal run of consecutive pings whose gaps stay below the gap threshold, so a gap *splits*
a track — the segmentation and Rule A are the same operation seen from two sides.

**No projection, ever.** Everything stays in WGS84 decimal degrees; distances come from a vectorised
haversine. Over a 60 km bay the great-circle error is centimetres, far below AIS positional noise, and
avoiding a projected CRS avoids the entire GDAL/PROJ stack. The anchorage GeoPackage is SQLite with WKB
geometry blobs, so stdlib `sqlite3` plus shapely reads it directly — no GeoPandas, no GDAL.

**Buffering is isotropic.** At 29.5 N a degree of longitude is 87% of a degree of latitude, so buffering
in raw degrees would make a "500 m" buffer reach 574 m east-west. Geometries are scaled into a locally
isotropic frame, buffered there, and scaled back.

---

## 5. Detection rules

Each rule module exposes the same `detect(tracks, cfg) -> DataFrame`, so adding or disabling one is a
one-line change and the map needs no special-casing. Every row carries numeric evidence and a
plain-English explanation.

### Rule A — AIS transmission gaps

A break in transmission by a vessel that was **under way inside the study area** and later
**reappeared inside the study area**. All must hold:

| | Condition | Threshold |
|---|---|---|
| a | interval between consecutive pings | > 1800 s |
| a′ | …and not more than | 86,400 s |
| b, c | both endpoints inside the study area | — |
| d | SOG at the last point before the gap | > 2.0 kn |
| e | implied transit speed across the gap | < 40 kn |
| f | last point clear of the study-rectangle edge | > 2000 m |

| Stage | Surviving |
|---|---:|
| Gaps over the 30-minute threshold | 6,423 |
| after 24-hour upper bound | 5,184 |
| after `SOG > 2 kn` before the gap | 1,275 |
| after 2 km edge margin | **506** |

Condition (d) alone removes 3,909 gaps — 75%. It is what stops moored vessels swamping the rule: a ship
alongside going quiet is a switched-off radio, not a vessel that went dark under way.

**False-positive sources.** Shore-receiver coverage holes (§2, finding 2 — 85% of candidates carry that
flag); vessels transiting behind structures or into sheltered berths; legitimate transponder
maintenance or power cycling.

### Rule B — loitering outside designated anchorages

A vessel effectively stationary for a sustained period somewhere that is neither a designated anchorage
nor an identifiable berth.

| Condition | Threshold |
|---|---|
| Speed | SOG < 0.5 kn |
| Duration | ≥ 60 min, ≤ 48 h |
| Containment radius | ≤ 500 m |
| Outside anchorages | + 500 m buffer |
| Not moored | `Status != 5` |
| Not at a berth | empirical mask, 200 m grid, ≥ 5 distinct vessels |

Funnel and discussion in §2, finding 1.

**False-positive sources.** Vessels awaiting a pilot; weather holds; dredging and construction spreads
legitimately holding station; tug fleets idling at a station. `VesselType` is recorded on every
detection so a reviewer can recognise these — and given towing vessels dominate this waterway, many
Rule B candidates are tugs.

### Rule C — physically implausible motion

Guarded to intervals of 10–600 s. Below 10 s, timestamp quantisation dominates and MMSI collisions
produce arbitrarily large apparent speeds; above 600 s, an averaged speed hides the real motion.

- **C1** — implied speed over a two-tier ceiling: an absolute 40 kn, plus a per-`VesselType` empirical
  ceiling at the 99.9th percentile of that type's own observed SOG. Types with under 1,000 samples fall
  back to the absolute ceiling, since a percentile from a handful of points is noise, not a ceiling.
- **C2** — `|implied − reported| > 15 kn`. Catches position jumps C1 misses because the reported SOG
  looks normal. This is the closest the project comes to a spoofing-like signature, which is exactly why
  it is never called one: a transponder fault, a receiver error, and two vessels sharing an MMSI all
  produce the same pattern.
- **C3** — turn rate. Unsatisfiable; see §2, finding 3.

A single bad GPS fix produces **two** consecutive violations — one jumping out, one jumping back — so
adjacent violations from the same vessel are clustered into one event. Without that, every position
error would double the count.

---

## 6. Threshold rationale

Every threshold lives in [`src/config.py`](src/config.py) with its rationale attached, and is labelled
**physical** (follows from vessel dynamics, regulation, or a documented property of the data),
**empirical** (derived from the data), or **heuristic** (a defensible choice that could have been made
differently).

**This distinction is the intellectual centre of the project and is never blurred.** A physical
threshold and a chosen one carry different evidential weight, and presenting them alike would
misrepresent how much of this analysis is actually grounded.

| Constant | Value | Kind | Basis |
|---|---:|---|---|
| `gap_min_s` | 1800 | physical | 30× the documented 1-min sampling rate |
| `gap_max_s` | 86400 | heuristic | Beyond 24 h the vessel has left the region or been laid up |
| `gap_min_sog_kn` | 2.0 | heuristic | "Under way"; without it port-side false positives swamp the rule |
| `gap_edge_margin_m` | 2000 | heuristic | Excludes vessels that merely left and re-entered the rectangle |
| `gap_max_transit_kn` | 40 | physical | Above this the displacement is a position error, not a transit |
| `loiter_max_sog_kn` | 0.5 | heuristic | Below typical drift |
| `loiter_min_minutes` | 60 | heuristic | Excludes waiting for a bridge, a lock, or traffic |
| `loiter_max_hours` | 48 | heuristic | Beyond this a stationary vessel is berthed or laid up |
| `loiter_radius_m` | 500 | heuristic | Anchor swing + GPS scatter |
| `anchorage_buffer_m` | 500 | heuristic | A vessel 50 m outside a charted line is anchored |
| `berth_grid_m` | 200 | heuristic | Roughly one ship length |
| `berth_min_distinct_mmsi` | 5 | heuristic | A cell used by this many different vessels is a berth |
| `speed_ceiling_kn` | 40 | physical | No commercial vessel in a confined bay exceeds this |
| `speed_ceiling_pct` | 99.9 | empirical | Per-type ceiling from that type's own observed SOG |
| `speed_mismatch_kn` | 15 | heuristic | Position-implied vs reported speed |
| `motion_max_dt_s` | 600 | physical | Longer intervals hide the real motion |
| `motion_min_dt_s` | 10 | physical | Below this, timestamp quantisation and MMSI collisions dominate |
| `turn_rate_deg_s` | 20 | heuristic | **Sampling-limited and unsatisfiable** — see §2 |
| `sog_sentinel` | 102.3 | physical | ITU spec value, confirmed empirically |
| `cog_sentinel` | 360 | physical | ITU spec value, confirmed empirically |
| `mmsi_mid_min/max` | 201–775 | physical | ITU Maritime Identification Digits range |

Three of these — `gap_max_s`, `loiter_max_hours` and `motion_min_dt_s` — were added *after*
hand-verifying detections against the raw data. See §9.

### Review priority

Not a risk score. Risk requires knowing consequences, and nothing in AIS speaks to consequences. What
can be ranked is how strongly an event violates its rule and how worth a look it is. Those are
different claims and this project keeps them apart.

Deliberately **categorical, not numeric**: a score of 0.87 would imply a calibration that cannot exist
without labels — false precision dressed as rigour.

| Priority | Assigned when | Count |
|---|---|---:|
| `review_first` | ≥ 3× threshold, no benign flags | 1,116 |
| `review` | 1.5–3× threshold, or a large violation with one benign flag | 878 |
| `low` | < 1.5× threshold, or two or more benign flags | 2,294 |

### Benign-flag distribution

Machine-generated for every detection — the ordinary explanations the data cannot rule out:

| Flag | A | B | C1 | C2 |
|---|---:|---:|---:|---:|
| `receiver_outage_cluster` | 429 | 0 | 0 | 0 |
| `near_bbox_edge` | 60 | 0 | 0 | 0 |
| `adjacent_anchorage` | 0 | 4 | 0 | 0 |
| *none* | 70 | 1,270 | 1,815 | 693 |

---

## 7. Validation

The archive carries no labels indicating which behaviours were actually anomalous. **There is therefore
no accuracy figure, no false-positive rate, and no precision or recall anywhere in this project** —
those require labels that do not exist, and reporting them would mean fabricating them.

Three things *can* be established. Each is reported with what it cannot show.

### 7.1 Threshold sensitivity

Re-run the full rule set at strict, baseline and permissive settings.

| Threshold set | Gap | Loiter | Anch. buffer | Ceiling | A | B | C1 | C2 | C3 | **Total** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Strict | 60 min | 120 min | 1000 m | 45 kn | 204 | 749 | 1,792 | 693 | 0 | **3,438** |
| Baseline | 30 min | 60 min | 500 m | 40 kn | 506 | 1,274 | 1,815 | 693 | 0 | **4,288** |
| Permissive | 15 min | 30 min | 0 m | 35 kn | 772 | 1,919 | 1,854 | 693 | 0 | **5,238** |

The total moves **1.52×** across a defensible range. But that headline is the least interesting number
here — sweeping each threshold individually shows the rules behave completely differently from one
another, and *that* is the finding.

![Candidate count against threshold, one panel per swept parameter](reports/figures/sensitivity.png)

| Swept parameter | Range | Candidates | Spread | Reading |
|---|---|---|---:|---|
| `speed_mismatch_kn` (C2) | 5 → 40 kn | 5,824 → 262 | **22.2×** | fragile |
| `gap_min_s` (A) | 900 → 7200 s | 772 → 173 | **4.5×** | sensitive |
| `loiter_min_minutes` (B) | 30 → 180 min | 1,878 → 538 | **3.5×** | sensitive |
| `speed_ceiling_kn` (C1) | 30 → 60 kn | 1,900 → 1,789 | **1.1×** | robust |
| `anchorage_buffer_m` (B) | 0 → 2000 m | 1,298 → 1,270 | **1.02×** | inert |

Four things worth saying out loud:

- **C2 is the fragile one.** Its count varies 22-fold across defensible thresholds. Any single C2
  number is essentially a restatement of the threshold, and it should be read that way. This is the
  strongest argument in the project for reporting sensitivity at all.
- **C1 is genuinely robust** — 1.1× while the absolute ceiling moves 30→60 kn — because the per-type
  *empirical* ceilings, not the absolute one, do nearly all the work. That vindicates building the
  data-derived tier rather than hardcoding one number.
- **The anchorage buffer is very nearly inert**: 0 m and 2000 m differ by 28 events out of ~1,280. This
  directly answers one of the project's own research questions — *how much does adding an authoritative
  boundary layer change the interpretation of otherwise identical loitering behaviour?* For this
  waterway: **almost not at all**, because after the berth mask the surviving candidates are nowhere
  near an anchorage anyway. The anchorage layer earns its place by making Rule B *interpretable*, not
  by changing its count.
- Every curve is monotone in the expected direction, which is the check that no comparison operator is
  inverted.

**Establishes:** that the headline numbers are not an artefact of threshold-fishing, and which rules'
numbers deserve the least trust.
**Cannot establish:** which setting is correct. There is no criterion for correct.

### 7.2 Synthetic anomaly injection

Known events are fabricated in tracks that produced no detections of their own, detection is re-run,
and the fraction that comes back is measured. Each rule is injected into a **separate copy** of the
data — a frozen vessel changes the berth mask and a deleted span changes the trajectory around it, so
injecting all three at once would make recovery unattributable. Fixed seed; an unreproducible
validation number is not a validation number.

50 events per rule, injected into 904 eligible vessels (sufficient history, no detections of their own):

| Rule | Injected | Recovered | Recovery rate |
|---|---:|---:|---:|
| A · gaps — delete a span from an under-way vessel | 50 | 45 | **90%** |
| B · loitering — freeze a moving vessel in place | 50 | 31 | **62%** |
| C1 · motion — displace a single position | 50 | 50 | **100%** |

Rule A's five misses produced resulting gaps spanning 41 min to 3.7 days. Deleting a span next to an
existing quiet period merges the two, and anything past the 24-hour upper bound is excluded by design —
so part of that 10% is the rule working, not failing.

**Rule B's 62% is the informative number, and it is not a bug.** Every one of the 31 recovered
injections produced a stationary run of extent 0 m. Of the 19 misses, **14 had run extent above the
500 m containment threshold** — median 4.9 km, maximum 47.5 km — because the frozen span abutted pings
where the vessel was *already* below the speed cutoff at other positions, and the run's bounding box
swallowed both.

That is a real property of the rule, not merely of the injection: **containment is measured over the
whole contiguous low-speed run rather than a sliding window, so a genuine pause embedded in a longer
slow drift is invisible to Rule B.** A sliding-window containment test would fix it and is the single
most worthwhile change to this rule.

A second, smaller mechanism accounts for 6 of the 19: freezing a vessel adds a stationary MMSI to its
200 m cell, and a cell already holding four distinct stationary vessels crosses the berth threshold
*because of the injection itself* (berth cells go 1,336 → 1,340). That quantifies the false-exclusion
cost of the mask that removes 94% of Rule B's raw candidates — it is not free, and this is the price.

**Establishes:** a genuine recovery rate, the only real performance number this project can produce.
**Cannot establish:** anything about naturally-occurring anomalies. It measures recovery of events
shaped like the injections, which were constructed to satisfy the rules' own preconditions. 62% is
best read as a lower bound on Rule B under this particular injection design.

### 7.3 Manual review

A seeded, rule-stratified sample of 20 detections for inspection on the map, written to
[`reports/manual_review.csv`](reports/manual_review.csv) with the `verdict` and `reason` columns blank.
They are deliberately blank: they are the author's judgment, and filling them programmatically would
defeat the purpose of a manual review.

**Establishes:** a defensible count of detections with a plausible benign explanation, plus concrete
examples for the demo.
**Cannot establish:** much on its own — n = 20 is small and the reviewer is the author. Both stated
openly.

### 7.4 What was cut

Negative sampling. It largely duplicates what manual inspection gives, at similar cost.

---

## 8. Example detections

Each is recomputable by hand from the evidence shown. Two of the four are probable false positives —
showing that the rules can be told apart from the truth is more convincing than showing only wins.

**A-000357 · plausible · `review_first`** — MMSI 367496580, towing vessel

> Vessel was under way at 3.5 kn and stopped transmitting for 23.6 h, reappearing 8.1 km away. Implied
> transit speed of 0.2 kn is plausible for the interval.

`gap_s=84941 · displacement_m=8100 · sog_before_kn=3.5 · implied_transit_kn=0.185` — no benign flags,
20 km clear of the rectangle edge on both sides.

**A-000351 · probable false positive · `review`** — same MMSI, flagged `receiver_outage_cluster`

> Vessel was under way at 18.3 kn and stopped transmitting for 23.7 h, reappearing 11.6 km away.

`gap_s=85396 · displacement_m=11572 · sog_before_kn=18.3`. Nearly identical to the example above, but
five or more other vessels went quiet in the same 30-minute window — the signature of a shore-receiver
outage rather than anything the vessel did. The rule cannot separate these from the data alone, so the
flag demotes the priority rather than deleting the row.

**B-000460 · plausible · `review_first`** — MMSI 368199740, towing vessel

> Vessel remained within 10 m for 46.2 h at a location outside all designated anchorages (buffered
> 500 m), not reporting moored status, and not in a grid cell used by other stationary vessels.

`duration_h=46.2 · extent_m=10.2 · max_sog_kn=0.2 · n_pings=2368`. A 10 m containment over 46 hours is
a vessel made fast to something. The honest reading is a single-user berth or a lay-up spot that no
other vessel used during the month, which is exactly the case the distinct-MMSI mask cannot see.

**C1-000284 · probable false positive · `review_first`** — MMSI 367308990

> Consecutive positions 61,358 m apart 10 s apart imply 11,927.1 kn, above the 10.7 kn empirical ceiling
> for this vessel type.

`dt_s=10 · distance_m=61358 · implied_speed_kn=11927 · reported_sog_kn=4.5`. 61 km in 10 seconds is not
a vessel; it is two different vessels transmitting the same MMSI. The 10-second interval floor removed
the most extreme of these, but MMSI collisions can occur at any interval, and they remain the dominant
signature in C1's extreme tail. Reported as such rather than dressed up.

---

## 9. Corrections found by hand-verification

One detection per rule was recomputed from the raw Parquet by code that does not import the rule
modules. Every evidence field matched exactly — and the exercise exposed three rules that were
arithmetically correct but methodologically wrong:

| Found | Meaning | Fix |
|---|---|---|
| A 473-hour "gap" | A laid-up vessel, not one that went dark under way | `gap_max_s = 86400` |
| A 246-hour "loiter", 21 m extent, 12,621 pings, `Status = 0` | A single-user berth the distinct-MMSI mask structurally cannot see | `loiter_max_hours = 48` |
| Two pings 1 s apart implying 42,890 kn | An MMSI collision, not a manoeuvre | `motion_min_dt_s = 10` |

A separate bug was caught by the test suite rather than by inspection: the sensitivity analysis
reported an identical Rule A count at every gap threshold, because the rule read the `is_gap` column
stamped by `trajectories.build()` under the *baseline* config instead of recomputing from the config it
was handed. Sweeping was measuring nothing. Both the fix and a monotonicity test are in
[`tests/test_rules.py`](tests/test_rules.py).

---

## 10. Limitations

- **No ground truth exists.** Nothing here establishes that a candidate event was genuinely anomalous.
  No accuracy, no false-positive rate, no precision or recall — those require labels that do not exist.
- **Receiver coverage is unknown.** 85% of Rule A candidates coincide with multi-vessel silence, which
  cannot be separated from vessel behaviour using AIS alone.
- **Turn rate is unobservable** at one-minute sampling; C3 cannot fire (§2).
- **MMSI is an imperfect vessel identity.** It can be reassigned, misconfigured, or transmitted by two
  vessels at once. The last produces apparent teleports and dominates C1's tail.
- **Self-reported fields are unreliable.** Navigation status is set by the crew and frequently stale —
  one 246-hour stationary period was reported as "under way using engine".
- **Rule B's containment test is global to the run, not windowed.** A genuine pause inside a longer
  slow drift is missed, because the bounding box is measured over the entire contiguous low-speed run.
  Injection puts a number on it: 14 of 19 missed injections failed this way (§7.2). A sliding-window
  containment test is the highest-value fix available to this project.
- **The berth mask improves with more data, and is not free.** It needs several distinct vessels per
  cell, so a single-day run masks far less than a month and Rule B's count is correspondingly inflated:
  a one-day clean-room run produced 370 Rule B candidates out of 465 total, against 1,274 of 4,288 for
  the month. It also excludes real events — 6 of 19 missed injections were masked out by their own
  presence in the cell.
- **The review sample is small and self-administered**: n = 20, reviewed by the author.
- **Single month, single bay, one set of thresholds.** Nothing here generalises without retuning.
- **NAD83 anchorages are treated as WGS84** — a 1–2 m difference, well below AIS noise.
- **Measured sampling is 70 s, not the documented 60 s**, so any threshold expressed as a multiple of
  the nominal rate is slightly conservative.

### Why rules and not machine learning

With no labels, a supervised model has nothing to learn from, and an unsupervised one produces scores
that could not be validated or explained. A rule that says a vessel covered 61 km in 10 seconds is
checkable by hand. An anomaly score of 0.93 is not. Given the same constraint again, the same choice.

---

## 11. Reproduce this

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows;  source .venv/bin/activate elsewhere
pip install -r requirements.txt

python -m src.acquire --anchorages   # ~2 MB boundaries (already committed)
python -m src.acquire                # ~9.5 GB, ~25 min, resumable per day
python -m src.acquire --provenance   # regenerate PROVENANCE.md from the manifest
python -m src.ingest --rebuild       # daily Parquet -> one interim file
python -m src.pipeline               # -> data/processed/detections.csv
python -m src.validate               # -> sensitivity, injection, review sample
python -m src.viz                    # -> docs/index.html + reports/figures/hero.png
pytest                               # 53 tests
```

Acquisition is resumable: a day whose Parquet already exists is skipped, so an interrupted run costs
one day rather than thirty. To try it without the full download, `python -m src.acquire --days 7 7`
fetches a single day and every later step works unchanged.

**Verified clean-room.** A fresh `git clone` into an empty directory, a fresh venv, `pip install -r
requirements.txt`, then the steps above: 53 tests pass, one day acquires and clips, the pipeline
produces 465 candidate events at config hash `4ca07b`, and the map and hero image are written. Clone
size 20 MB.

Python 3.14.7 on Windows; all dependencies ship cp314 wheels, so nothing builds from source.

---

## 12. Repository map

```
src/
  config.py        bbox, dates, every threshold + rationale + physical/heuristic label
  acquire.py       resumable bulk download, per-day clip, provenance manifest
  ingest.py        daily Parquet -> one interim file; extract profiling
  clean.py         8 ordered filters, named counters, balance assertion
  geo.py           haversine; GeoPackage reader; anchorage union/buffer; PIP
  trajectories.py  Δt, Δdist, implied speed, signed Δcourse, gap segments
  rules/
    gaps.py        Rule A  + receiver-outage clustering
    loitering.py   Rule B  + empirical berth mask
    motion.py      Rule C1 / C2 / C3
  schema.py        the common detection row; language guard
  priority.py      categorical review priority
  pipeline.py      end-to-end run
  validate.py      sensitivity, synthetic injection, review sampling
  viz.py           Folium map, hero PNG, berth-mask diagnostic
notebooks/
  analysis.ipynb   end-to-end; produces every number in this README
data/
  processed/detections.csv    committed -- real output without running anything
  boundaries/Anchorage/       committed -- needed to reproduce Rule B
  raw/PROVENANCE.md           committed -- generated from the download manifest
reports/
  figures/                    hero, berth mask, sensitivity, distributions
docs/index.html               the live map (GitHub Pages)
tests/                        geometry, trajectories, rules, schema
```

### References

- [NOAA Marine Cadastre AIS data](https://marinecadastre.gov/ais/) — archive and data dictionary
- [Bulk AIS archive](https://coast.noaa.gov/htdata/CMSP/AISDataHandler/) — the daily files used here
- [Anchorage dataset](https://marinecadastre.gov/downloads/data/mc/Anchorage.zip) — federal anchorage
  boundaries, compiled from CFR/ENC/RNC
- 33 CFR 110 — anchorage regulations, including Galveston Bay
