#!/bin/bash
# Keep the 4K RGBA stream in pipes. An incomplete render must fail the full pipeline.
set -euo pipefail

master=DJ-Harambot-4K.mp4
share=DJ-Harambot-1080p.mp4
color=(-color_primaries bt709 -colorspace bt709 -color_trc bt709 -color_range tv)

ffmpeg -v error -threads 8 -i "$1" -an -filter_threads 5 \
    -vf "scale=in_color_matrix=bt709:out_range=full,format=rgba" \
    -fps_mode passthrough -pix_fmt rgba -f rawvideo - |
    ./show 2160 run |
    ffmpeg -v error -nostats -f rawvideo -r 60 -pix_fmt rgba -video_size 2160x3840 -i - \
        -i club.wav -map 0:v:0 -map 1:a:0 -map_metadata -1 -filter_threads 6 \
        -vf "scale=out_color_matrix=bt709:out_range=limited:flags=accurate_rnd+full_chroma_int,format=yuv420p,setsar=1" \
        "${color[@]}" -c:v libx264 -preset veryfast -crf 15 -threads 14 -profile:v high \
        -level:v 5.2 -maxrate 84M -bufsize 105M -g 60 -c:a aac -b:a 288k \
        -movflags +faststart -metadata title="DJ Harambot" "$master"

ffmpeg -v error -xerror -i "$master" -vf "scale=1080:1920:flags=lanczos" \
    -c:a copy -c:v libx264 -pix_fmt yuv420p -preset fast -crf 16.7 -g 60 \
    "${color[@]}" -movflags +faststart "$share"
