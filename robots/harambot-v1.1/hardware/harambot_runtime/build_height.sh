#!/bin/bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
mkdir -p .cache
output=$(mktemp .cache/height.XXXXXX)
trap 'rm -f -- "$output"' EXIT
cc -O3 -Wall -Wextra -Werror -std=c11 -fPIC -shared height.c -o "$output" -lm
chmod 755 "$output"
mv -f -- "$output" .cache/libheight.so
