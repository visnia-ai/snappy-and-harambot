#!/bin/bash
# The depth model obstacle avoidance reads the camera with: Apple's Core ML build of Depth Anything V2 Small
# (DepthAnythingV2SmallF16, 49.8 MB, Apache-2.0), from huggingface.co/apple/coreml-depth-anything-v2-small.
# It is not committed: run this once per checkout, before building the app. Without it the app builds and
# obstacle avoidance says "No depth model in this build".
set -euo pipefail
cd "$(dirname "$0")/Harambot"
package=DepthAnythingV2SmallF16.mlpackage
base=https://huggingface.co/apple/coreml-depth-anything-v2-small/resolve/main/$package
while read -r sum path; do
    file="$package/$path"
    if [ -f "$file" ] && [ "$(shasum -a 256 "$file" | cut -d' ' -f1)" = "$sum" ]; then continue; fi
    mkdir -p "$(dirname "$file")"
    curl -fL --retry 3 -o "$file.part" "$base/$path"
    if [ "$(shasum -a 256 "$file.part" | cut -d' ' -f1)" != "$sum" ]; then
        rm -f "$file.part"
        echo "Checksum mismatch for $path: the published model has changed." >&2
        exit 1
    fi
    mv "$file.part" "$file"
done <<'SUMS'
2883ae290c48fe916dc5ececac03a7d847fa277165a49ef5652fa1d2b9cb55f7 Manifest.json
44ac97a3efcfd52113183fb2862ff59cd0368e9ec2e30a90a54980dd11407042 Data/com.apple.CoreML/model.mlmodel
fa60d9b6a155734f59029ebb882fd54e549bfaee3539c1a9cbd2cbbab64a0fed Data/com.apple.CoreML/weights/weight.bin
SUMS
echo "Depth model ready: Harambot/$package"
