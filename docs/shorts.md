# Cutting a Short from this pipeline

What was learned making episode 1. Each rule below cost a rebuild to find, so it is written
down rather than rediscovered on episode 5.

## Frame geometry

- **1080x1920, 30 fps, H.264 (`avc1`).** The source is already 1080x1920 — render with
  `--max-dim 1920` or `render.py` upscales from its 1280 default and softens every box.
- **The bottom ~20% belongs to YouTube** (384 px of a 1920 frame): like/comment/share column,
  channel strip, description. Nothing readable goes there. This is why "put the text at the
  bottom" cannot be taken literally — the text strip sits at y≈1250–1410, which is as low as
  it goes and still gets read.
- **Both HUD panels sit at the top** (`render.py --totals-corner tr`): live tally top-left,
  running totals top-right. That keeps the lower two-thirds free for caption strips. They
  clear each other at ~350 px + ~640 px on a 1080 frame — a clip with a longer class list
  grows the right panel, so check it before assuming.
- **Panels are sized off the text, not padded to a shape.** `SCALE`/`CHAR_W` in `render.py`
  move together; changing one without the other breaks the box width.

## Text

- **A fixed-width strip, not a bubble.** A scrim that resizes per card makes the text jump
  between shots. Constant margins, left-aligned, and it reads as a subtitle track.
- **Small beats big.** 60 px headline / 36 px sub over footage. The first cut used 78/44 and
  it fought the image.
- **Scrim at ~120/255 alpha.** Enough ground to stay legible when a white car passes under it,
  light enough that the traffic still shows through.
- **SF Pro (`/System/Library/Fonts/SFNS.ttf`) with `set_variation_by_name`.** Heavy for the
  outro, Bold for headlines, Medium for subs. Hershey (OpenCV's built-in) looks like a
  debug overlay — fine for the HUD, wrong for the title cards.

## Pacing

- **Freeze the clip while a card is on screen, resume after.** Text over moving traffic asks
  the viewer to read and watch at once and they do neither. The still frame gives the sentence
  a beat and the motion restarting works as a cut. Costs ~2.8 s per card.
- **Open on the payoff.** Episode 1 starts with boxes, labels and the live tally already
  running. A cold open of raw footage tests the viewer's patience in the two seconds where
  they decide.
- **~48 s of a 60 s budget.** Four cards plus a chart outro fills it. More cards means fewer
  seconds of footage, not a longer video.
- The frozen frame is whichever frame the card starts on. Nudge the card's start time by a
  tenth or two if it lands mid-pan on an ugly composition.

## The chart outro

- Bars that grow in over ~0.6 s with an ease-out, then hold. Drawn in PIL, not matplotlib —
  the chart has to match the overlay's typography, and per-frame matplotlib is slow.
- Apple system colours per class (car red, motorcycle orange, truck green, bus blue), on
  `#0B0B0C`.
- **Two lines of provenance under every chart** — what the number is a share of, and how much
  footage it came from. A number with no denominator is the thing that gets challenged in the
  comments.

## Honesty in a 48-second edit

The overlay carries its own caveats and they stay on screen: the cumulative tally is labelled
`(upper bound)` and the id lifetime sits next to it. Do not cut a claim the pipeline cannot
support — "544 vehicles in 51 seconds" is defensible because it is what the tracker saw;
"544 vehicles passed" would not be.

## Chart layout

The note under a chart follows the last bar (`y + 40`), it is not parked at a fixed height —
the first cut pinned it near the bottom safe line and row 4 of a four-row chart ran straight
through it. Bars start at y=560 with a 175 px step, which leaves a four-row chart plus two
note lines finishing around y=1350, clear of the reserved zone.

## Posting

- **Add audio in the YouTube editor.** These files are silent; silent Shorts get suppressed.
- **Pick the thumbnail frame manually** — the default lands on the black outro.
- One episode per day, same slot. The end card names tomorrow's episode.
- Answer comments in the first two hours; comment velocity is the early signal you control.
- The same file posts unmodified to Reels and TikTok.
- Titles and descriptions for all four episodes: `docs/shorts-posts.md`.
