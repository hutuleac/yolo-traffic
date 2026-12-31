# Post copy — the four Shorts

Files are in `output/shorts/` (gitignored). Cut with `uv run python short.py <1-4>`.
Production rules: `docs/shorts.md`.

**Before posting any of them:** add audio in the YouTube Shorts editor (these files are
silent, and silent Shorts get suppressed), and pick the thumbnail frame by hand — the
default lands on the black outro.

The repo line in each description assumes `github.com/hutuleac/yolo-traffic` is public.
Check that before posting, or delete the line.

---

## Part 1 — `01-can-my-phone-count-this.mp4` (47.8 s)

**Title**
> I pointed my phone at Bangkok traffic and let AI count every vehicle

**Description**
```
A Saturday project, done in between an espresso, the kids, and washing the car.

Phone footage of a Bangkok intersection → YOLO26 detects every vehicle → ByteTrack
follows each one across frames → pandas turns 198,000 rows of boxes into an answer.

The result: in a typical frame, 50% cars, 39% scooters, 8% trucks, 3% buses.
Measured over 224 seconds. The tracker handed out 1,201 ids, which is an upper bound on
vehicles, so I report shares and not counts.

Runs on a laptop. No cloud, no GPU rental, no model training.

Part 2 tomorrow: the check I ran before any of this, that nearly killed the project.

Code: github.com/hutuleac/yolo-traffic
Python · YOLO26 · ByteTrack · OpenCV · pandas
```

**Hashtags** `#python #computervision #yolo #machinelearning #buildinpublic`

**Pinned comment**
> Everything you see is drawn from one file of tracking data — boxes, trails, live counts.
> Ask me anything about the pipeline, I'll answer all of them today.

---

## Part 2 — `02-the-check-that-nearly-killed-it.mp4` (41.1 s)

**Title**
> The 30-second check that nearly killed my computer vision project

**Description**
```
Before writing a line of analysis I checked one thing: does the camera hold still?

It did not. All four clips are handheld — peak drift of 852 to 9,322 pixels, and never
more than 2.5 seconds where the frame stays within 10 px of itself.

That matters, because a counting line is drawn once and lives at fixed coordinates.
On a drifting frame it counts nothing. So directional counts, queue waits and the
traffic-signal cycle all went out, and the project became about what a moving camera
CAN measure.

Bonus trap: the textbook method for this (cv2.phaseCorrelate) returns pure noise on dense
night traffic — no dominant global shift to lock onto, every response came back ~0.00.
ORB features + RANSAC on the static background works, because it throws the moving
vehicles out as outliers.

Part 3 tomorrow: half my vehicles turned out to be ghosts.

Code: github.com/hutuleac/yolo-traffic
Python · OpenCV · ORB · RANSAC
```

**Hashtags** `#computervision #opencv #python #datascience #buildinpublic`

**Pinned comment**
> Cheapest lesson in the whole build: measure your input before you trust your output.
> The gate is ~60 lines and it runs before anything else now.

---

## Part 3 — `03-half-my-vehicles-were-ghosts.mp4` (41.2 s)

**Title**
> Half the vehicles I counted did not exist

**Description**
```
My tracker kept losing vehicles that were plainly visible. A scooter would get an ID,
flicker, and come back as a brand new vehicle. 3,092 "vehicles" in 224 seconds of footage.

The bug was mine, not ByteTrack's. I was passing conf=0.25 to the detector — and that
filter runs BEFORE the tracker sees anything. ByteTrack's whole trick is a second matching
pass over LOW-confidence boxes: a scooter half-behind a bus drops to ~0.15 for a few frames
and has to still reach the tracker. I was throwing exactly those away.

conf 0.25 → 0.10, match_thresh 0.8 → 0.9, track_buffer 30 → 90.
3,092 IDs → 1,851. Median track life 0.53 s → 1.67 s. Same footage, same model.

Later I merged duplicate boxes, moved to YOLO26s and re-tuned the tracker: 1,201 IDs,
3.60 s. Still an upper bound, but most of those first 3,092 were never separate vehicles.

Read the config of the thing you're wrapping.

Part 4 tomorrow: the one number that survived all of this.

Code: github.com/hutuleac/yolo-traffic
Python · YOLO26 · ByteTrack
```

**Hashtags** `#computervision #python #objecttracking #yolo #machinelearning`

**Pinned comment**
> If you use YOLO + ByteTrack: the `conf` you pass to `.track()` gates what the tracker
> ever sees. Set it low and let `new_track_thresh` decide what becomes a track.

---

## Part 4 — `04-the-number-that-survived.mp4` (41.1 s)

**Title**
> Three clips agreed. The fourth caught a different moment

**Description**
```
The question was simple: how much of this road is scooters?

Three clips answered 39%, 38%, 40% — same night, different framings, about the same number.
The fourth said 29%.

The fourth wasn't wrong data. It catches a queue moving off: scooters waiting at the front
leave first. Its scooter share falls from 55% in the first 3 seconds to 19% in the last,
with the stop line in view the whole time. That's timing, not a different road.

Which is why every share here is reported per segment next to the aggregate. A single
number with no spread hides exactly this.

Also why the headline metric is a SHARE and not a count: fragment one car into three
tracks and the count triples, but the per-frame proportion doesn't move at all.

The detector matters too: the old one read some scooters as cars, and said 21% here.

That's the series. Four clips, one intersection, a lot of respect for traffic surveys.

Code: github.com/hutuleac/yolo-traffic
Python · YOLO26 · ByteTrack · pandas
```

**Hashtags** `#datascience #computervision #python #dataanalysis #buildinpublic`

**Pinned comment**
> The full write-up, including everything that failed, is in the repo README under
> "Read the numbers honestly".
