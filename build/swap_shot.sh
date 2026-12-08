#!/bin/bash
# Swap a real ChannelX screenshot into the phone screen and render both variants.
# Put the screenshot at build/shot.png (or .jpg / .jpeg) first, and make sure the
# frame sequence exists: python3 promo.py render 0 780
set -e
cd "$(dirname "$0")"
[ -f shot.png ] || [ -f shot.jpg ] || [ -f shot.jpeg ] || { echo "no screenshot: put it at build/shot.png"; exit 1; }
[ -f frames/0779.png ] || { echo "render the frames first: python3 promo.py render 0 780"; exit 1; }
AUDIO="../audio/mixA.m4a"
OUT=".."
for CHIP in 0 1; do
  rm -f frames/048[6-9].png frames/049?.png frames/05[0-8]?.png
  SHOT_CHIP=$CHIP python3 promo.py render 486 590 >/dev/null
  ffmpeg -y -v error -framerate 60 -i frames/%04d.png -c:v libx264 -profile:v high \
         -level 4.2 -crf 18 -preset slow -pix_fmt yuv420p /tmp/channelx-video-only.mp4
  if [ "$CHIP" = "0" ]; then NAME=channelx-promo-clean.mp4; else NAME=channelx-promo-sample-data.mp4; fi
  ffmpeg -y -v error -i /tmp/channelx-video-only.mp4 -i "$AUDIO" -map 0:v -map 1:a \
         -c:v copy -c:a aac -b:a 192k -ar 48000 -movflags +faststart "$OUT/$NAME"
  echo "wrote $NAME"
done
