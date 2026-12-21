#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
export CLANG_MODULE_CACHE_PATH="$tmp/modules"
swiftc -target "$(uname -m)-apple-macosx13.0" Snappy/{Protocol,ShutdownKey,Remote,PowerTrace,FilmPlan}.swift Tests/Integration.swift -o "$tmp/test"
../../../.venv/bin/python Tests/simulated_pi.py --check "$tmp/test"
