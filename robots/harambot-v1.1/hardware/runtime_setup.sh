#!/bin/bash
# Harambot v1.1: what hardware/harambot_runtime needs on the Pi (after pi_setup.sh). Run on the Pi:
#   cd ~/harambot/hardware && sudo bash runtime_setup.sh
# numpy from Debian; Adafruit's BNO08x driver (CircuitPython on Blinka) in ~/harambot/.venv, which also sees the
# system packages. I2C at 400 kHz, Adafruit's advice for the BNO085 on a Pi (needs a reboot). Idempotent.
set -euo pipefail
[ "$(id -u)" = 0 ] || { echo "run with sudo"; exit 1; }
USER_NAME=${SUDO_USER:-harambot}
HOME_DIR=$(getent passwd "$USER_NAME" | cut -d: -f6)
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
apt-get update -qq
apt-get install -y -qq python3-numpy python3-venv python3-pip gcc libc6-dev >/dev/null
grep -q '^dtparam=i2c_arm_baudrate=' /boot/firmware/config.txt || echo 'dtparam=i2c_arm_baudrate=400000' >> /boot/firmware/config.txt
sudo -u "$USER_NAME" python3 -m venv --system-site-packages "$HOME_DIR/harambot/.venv"
sudo -u "$USER_NAME" "$HOME_DIR/harambot/.venv/bin/pip" install -q adafruit-blinka adafruit-circuitpython-bno08x
sudo -u "$USER_NAME" bash "$SCRIPT_DIR/harambot_runtime/build_height.sh"
echo "Done. Reboot once for the I2C speed: sudo reboot"
