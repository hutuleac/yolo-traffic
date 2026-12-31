# The four films, one per clip

| Film | Clip | Story | Look |
|---|---|---|---|
| `road` | IMG_0649 | Who owns the road: 39% of detected vehicles, 23% of vehicle area | road paint |
| `launch` | IMG_0650 | Scooters waiting at the front leave first: 55% to 19% | timing screen |
| `bridge` | IMG_0655 | Two sides of one footbridge: 52% (8 s) against 19% (2.4 s) | split screen |
| `giant` | IMG_0656 | Trucks: 8% of vehicles, 34% of boxed vehicle area | hazard yellow |

    uv run python video/road/scripts/prep.py            # road: assets and data.json
    uv run python video/road/scripts/build.py           # road: page
    uv run python video/road/scripts/films.py prep      # the other three: footage and numbers
    uv run python video/road/scripts/films.py build     # the other three: pages
    cd video/<film> && npm run render

`assets/music.wav` (local only) comes from ACE-Step 1.5 via `~/Projects/Models-Local/ace-music.py`,
one take per film. Sound effects are the bundled HyperFrames ones.

Limits: the bridge film's second side is a 2.4 s look; a lorry is often boxed in parts; far
vehicles are missed; blur was spot-checked, not reviewed frame by frame; sound was measured,
not heard.
