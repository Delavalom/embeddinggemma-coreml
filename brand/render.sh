#!/bin/sh
# Render the Labs style cards in cards.html to 2x PNGs with headless Chrome.
# Usage: sh brand/render.sh
#   brand/banner.png and brand/card-*.png: shown in README.md, committed.
#   brand/out/portrait.png (1080x1350 social post) and brand/out/social-preview.jpg (1280x640, under GitHub's
#   1 MB limit for Settings > Social preview): not committed, rebuilt here.
set -e
cd "$(dirname "$0")"
mkdir -p out
CHROME="${CHROME:-/Applications/Google Chrome.app/Contents/MacOS/Google Chrome}"
render() {  # id width height output
  rm -f "$4"
  "$CHROME" --headless=new --disable-gpu --hide-scrollbars --force-device-scale-factor=2 \
    --default-background-color=00000000 --virtual-time-budget=10000 \
    --window-size="$2,$3" --screenshot="$4" "file://$PWD/cards.html?card=$1" >/dev/null 2>&1 || true   # Chrome can exit non-zero after writing the screenshot
  [ -s "$4" ] || { echo "error: $4 was not written" >&2; exit 1; }
  echo "brand/$4 $(sips -g pixelWidth -g pixelHeight "$4" | awk '/pixel/{printf $2" "}')"
}
render banner 1280 640 banner.png
render speed 900 260 card-speed.png
render size 900 260 card-size.png
render match 900 260 card-match.png
render portrait 1080 1350 out/portrait.png
# GitHub's social preview takes 1280x640 up to 1 MB: a 1x JPEG of the banner
sips -s format jpeg -s formatOptions 85 -z 640 1280 banner.png --out out/social-preview.jpg >/dev/null
echo "brand/out/social-preview.jpg $(($(wc -c < out/social-preview.jpg) / 1024)) KB"
