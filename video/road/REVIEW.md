# Review of renders/road.mp4 (40 s)

- `hyperframes check` passes. Warnings: one large file; some lines sit just past the Shorts
  safe area; three captions are up to 0.1-1 s short of the reading-time floor.
- Frames from the rendered file read at 8 moments; blur checked every 24 frames of street.mp4.
- Sound: measured, not heard. -14.2 LUFS, -1.0 dBTP. Effects are the bundled HyperFrames ones;
  only the music comes from a local model.
- Numbers: data.json, computed by prep.py from output/*/tracks.parquet.
- Weak spots: far silhouettes are rough, the blur is blocky, and one of the model's four
  "trucks" is a bus (the film says so).
