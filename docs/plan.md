# Traffic analytics from intersection footage

## Outcome (2026-08-22) — read this first

The footage arrived and **failed Step 0**. All four clips are handheld phone pans: 852–9322 px of
peak camera drift, no window longer than 2.5 s under 10 px, and 1080×1920 rather than the assumed
4K. Everything below that depends on a fixed frame — directional counts, queue wait, signal cycle
— is built but unusable on this footage and needs a re-shoot from a clamp or tripod. The signal
cycle additionally needs ~6 min of footage against `cycle_lag_range: [30, 180]`; the longest clip
is 224 s.

What was built instead, and works on a panning clip:

- `step0.py` — the gate, now an actual script. **Not `cv2.phaseCorrelate`** as specced below:
  on dense night traffic it locks onto nothing (response ~0.00) and returns noise. ORB + RANSAC
  affine on the static background instead.
- `fleet.py` — zone-free metrics. Modal split as a share of vehicle-seconds (immune to track
  fragmentation) plus the by-track cross-check, reported per 10 s segment so framing effects are
  visible rather than averaged away. Result: car 51–56%, motorcycle 33–36% across three clips.
- `render.py` — annotated video re-rendered from the parquet, no second detection pass.
- `process.py --track-only` — the CLI path that does not require lines.

The plan below is kept as written for the reasoning, not as current instructions.

## Context

The YOLO café repo (`~/Projects/YOLO`, 976 LOC) does person detection + ByteTrack → parquet →
zone occupancy/dwell/role metrics. Peter has night footage of a dense Bangkok-style intersection
(vertical phone shot from a footbridge; ~70% scooters, wet asphalt, headlight glare) and wants
counting/classification analytics out of it.

**The video is not here yet.** `Cars-input/` holds 4 JPEGs at 665×1182 — a messaging re-compress,
not source. Nothing runs until the real file lands.

Wanted outputs: directional counts by class, modal split, signal-cycle + queue wait, annotated video.

## Decision: new sibling project, seeded by copy

`~/Projects/Traffic`, `git init`, copy `track.py` + `process.py`, **do not copy `analyze.py`**.

Why not a branch/fork of YOLO: the café `CLAUDE.md` is a list of hard-won constraints that are
*false* for traffic — `stride: 3`, `classes=[0]`, zone-dwell semantics, colour-signature identity,
staff/customer roles — and 21 tests pin café meaning. One repo means every constraint grows an
"except traffic" clause. Copying 500 lines is cheaper than parameterising them.

`resolve_identities()` is deliberately **dropped**, not ported. It merges tracks by HSV colour
signature; the café repo already documented that this dies under backlight (`passersby` zone).
Headlights on wet asphalt at night is that failure mode everywhere in frame. Traffic wants
counting, not re-identification.

## Step 0 — gate before any analytics (blocking)

Two checks on the real video, before writing a line of analysis:

1. **Frame drift.** (Superseded — see Outcome. phaseCorrelate does not work here.)
   `cv2.phaseCorrelate` between grayscale frame 0 and the last frame. If the
   shift is more than a few px, the camera was handheld and a fixed counting line is meaningless
   — stop and report, don't plan around it. Every deliverable below assumes a locked-off frame.
2. **Resolution + fps.** If the source is also ~665px wide, dense night scooters are not
   detectable at `conf: 0.30`; the honest answer is "send the original off the phone."

## Changes to `track.py` (copied)

- `classes=[1, 2, 3, 5, 7]` — bicycle, car, motorcycle, bus, truck. **Never class 0.** YOLO fires
  on the rider *and* the bike as separate objects; including person inflates every count.
  Rider↔bike association is out of scope — a `ponytail:` comment names it as the known ceiling.
- Store `class_id` in `tracks.parquet` (one extra column in the row tuple + DataFrame columns).
- Delete `signature()`, `sigs`, and `signatures.parquet`. ~25 lines out.
- Keep the corrupt-frame recovery loop verbatim — it is codec-level, domain-agnostic.
- Zone polylines in the annotator become line/box overlays.

## Changes to `process.py` (copied)

- `ZONE_NAMES` → `["count_line_a", "count_line_b", "stop_box"]`. The existing click tool already
  stores source coordinates and renders `zones_check.png`; a counting line is just a 2-point
  polygon, so `--draw-zones` works unchanged for lines (relax the `len(current) < 3` check to 2).
- Rename the flag `--draw-zones` → `--draw-lines`. Nothing else in the CLI changes; `--analyze-only`
  and `--no-video` port as-is.

## New `analyze.py` (fresh, target ~200 lines)

All four metrics derive from `tracks.parquet` post-hoc, so the `--analyze-only` ~1 s tuning loop
survives. Deliberately **not** using `sv.LineZone`: it only works inside the tracking pass, which
would force a full re-track for every threshold tweak.

1. **Directional counts.** Per track, walk its anchor points in time order; a crossing is a sign
   change of the 2D cross-product `(p − line_start) × line_dir`. Sign of the change = direction.
   ~15 lines. Emits `{line: {"a_to_b": n, "b_to_a": n}}` split by class.
2. **Modal split.** Majority-vote `class_id` per `track_id` (class flickers frame to frame), then
   `value_counts()`. One aggregation.
3. **Queue wait.** Per track, seconds inside `stop_box` with anchor travel ≤ N box-heights —
   the café's `customer_max_travel` normalisation, reused verbatim as a concept. Report median
   and p90 wait.
4. **Signal cycle.** Per-second crossing count series → `np.correlate` autocorrelation, argmax
   over lags 30–180 s = cycle length. Nearly free, and the non-obvious one.

Reporting: keep `_md_table()` and the metrics.json/summary.md/chart shape from the café
`analyze.py` — that scaffolding is domain-free and worth copying into the new file.

**Durations come from `video_time_s`, never row counts.** Same rule as the café repo.

## `config.yaml`

New file, same shape. Key deltas: `stride: 1` (see below), `conf` likely lower for night,
`classes`, `queue_max_travel`, `cycle_lag_range`.

**`stride: 3` does not port.** The café validated it on people who dwell. A scooter at 30 km/h
moves ~1–1.7 m between processed frames at 5 fps — roughly its own length, so IOU between
consecutive processed frames goes to zero and ByteTrack fragments every track. Start at stride 1
and re-run the café's Phase 3 comparison with vehicles before raising it.

## Out of scope (named, not built)

Speed estimation (needs ground-plane homography + a known reference length), helmet detection
(second model), rider↔bike association, cross-session re-identification.

## Verification

1. Step 0 gate passes (drift < few px, source resolution sane).
2. `--draw-lines` → eyeball `zones_check.png` at full res; lines sit on the stop bar and the
   crossing mouth.
3. Full run → `annotated.mp4` spot-check: do the boxes track scooters through the pack, or do
   IDs churn every second? This is the stride-1 sanity check.
4. Hand-count one 60 s window from the annotated video against the tool's directional count for
   that window. Within ~10% is the bar; anything worse means occlusion is eating the pack and the
   line should move toward the camera.
5. `uv run pytest` — one small `test_analyze.py`: line-crossing sign change (both directions +
   a track that touches the line without crossing), majority class vote, queue dwell excludes
   moving vehicles. Four tests, written before the code.
