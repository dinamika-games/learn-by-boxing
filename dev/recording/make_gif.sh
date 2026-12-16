#!/bin/bash
# Make the GIF of the README from a recording of record_screen.py (1280 x 720 of the whole screen, the browser
# maximized): the bits given in seconds are cut out and joined, cropped to the page under the browser's bars, the
# face in the camera picture (top left in a fight) blurred a little, 640 wide, 8 frames a second, no dithering.
#
#     dev/recording/make_gif.sh ~/Videos/learn-by-boxing.mkv docs/gameplay.gif "21 33" "46 49" "61 63.5" "73.5 76"
#
# The crop (the page from y = 118) and the camera box (x 28, y 61 in the page, 168 x 82) fit Chrome with its bar
# "not your default browser" on a 16:9 screen; check them in a frame of a new recording. About 20 s give 6-7 MB.
set -euo pipefail
in=$1
out=$2
shift 2
filters=""
inputs=""
n=0
for bit in "$@"; do
  read -r from to <<<"$bit"
  filters="$filters[0:v]trim=$from:$to,setpts=PTS-STARTPTS[s$n];"
  inputs="$inputs[s$n]"
  n=$((n + 1))
done
filters="$filters${inputs}concat=n=$n:v=1:a=0,crop=1280:602:0:118,split[page][box];"
filters="$filters[box]crop=168:82:28:61,boxblur=5:2[face];[page][face]overlay=28:61,"
filters="${filters}scale=640:-2:flags=lanczos,fps=8,split[gif][stats];"
filters="$filters[stats]palettegen=max_colors=128:stats_mode=diff[palette];"
filters="$filters[gif][palette]paletteuse=dither=none:diff_mode=rectangle"
ffmpeg -v error -y -i "$in" -filter_complex "$filters" "$out"
