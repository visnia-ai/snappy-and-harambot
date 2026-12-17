#!/bin/sh
# Copy the runtime to the Pi (~/snappy-runtime, with tools/hd1910.py beside it) and install what it needs in ~/snappy.
#   robots/crab-hd1910-hang/runtime/deploy.sh [user@host]      (default snappy.local, as the user ssh picks: yours, or ~/.ssh/config's)
# Policies: copy a robogym run's policy.onnx and policy.json to ~/policies/<run>/ on the Pi.
set -e
HOST=${1:-snappy.local}
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../../.." && pwd)
# calibration.json is the robot's own once it has measured its IMU there: copied only when the Pi has none (bring a
# measured one back with: scp $HOST:snappy-runtime/calibration.json robots/crab-hd1910-hang/runtime/)
rsync -a --delete --exclude logs --exclude logs_pi --exclude logs_fake --exclude __pycache__ --exclude tests --exclude deploy.sh --exclude calibration.json \
  "$HERE/" "$HOST:snappy-runtime/"
rsync -a --ignore-existing "$HERE/calibration.json" "$HOST:snappy-runtime/"
rsync -a "$REPO/tools/hd1910.py" "$HERE/../analysis/crouch_planner.py" "$HERE/../analysis/crouch_planner.npz" "$HERE/../analysis/zero_planner.py" "$HOST:snappy-runtime/"
ssh "$HOST" 'test -x ~/snappy/bin/python || python3 -m venv --system-site-packages ~/snappy
~/snappy/bin/pip install -q aiohttp onnxruntime numpy pyserial adafruit-circuitpython-bno08x && mkdir -p ~/policies && echo deployed'
