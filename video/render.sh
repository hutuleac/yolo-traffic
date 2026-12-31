#!/bin/sh
# Render the films and level their audio:  video/render.sh [film ...]
set -e
cd "$(dirname "$0")"
for f in ${@:-road launch bridge giant}; do
  (cd "$f" && node "$HOME/.claude/skills/hyperframes/scripts/plugin-cli.mjs" render --output "renders/$f.mp4")
  ffmpeg -v error -y -i "$f/renders/$f.mp4" -c:v copy -af loudnorm=I=-14:TP=-1.5:LRA=11 -ar 48000 \
    -c:a aac -b:a 192k -movflags +faststart "$f/renders/level.mp4"
  mv "$f/renders/level.mp4" "$f/renders/$f.mp4"
done
