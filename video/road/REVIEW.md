# Review of renders/road.mp4

- Checked: `hyperframes check` passes (warnings: one large file; a few lines just past the
  Shorts safe area). Frames from the rendered file read at 12 moments.
- Sound: measured, not heard. -14.0 LUFS, -1.0 dBTP.
- Numbers: all from data.json, which prep.py computes from output/*/tracks.parquet.
- Weak spots: silhouettes of far vehicles are small and rough; heads and plates are blocky blurs.
