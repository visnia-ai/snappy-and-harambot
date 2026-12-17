#!/bin/bash
# Harambot v1.1: one-time Raspberry Pi 3 A+ setup (Raspberry Pi OS Lite, trixie). Run on the Pi as root:
#   scp hardware/pi_setup.sh harambot@harambot.local: && ssh -t harambot@harambot.local sudo bash pi_setup.sh
# - full PL011 UART on GPIO14/15 (serial0) for the servo bus: Bluetooth moved off it, serial console removed
# - I2C on for the IMU (bonnet J4), i2c-tools for i2cdetect
# Idempotent; keeps config.txt.orig / cmdline.txt.orig. Reboot afterwards.
set -euo pipefail
[ "$(id -u)" = 0 ] || { echo "run with sudo"; exit 1; }
USER_NAME=${SUDO_USER:-harambot}
cd /boot/firmware
cp -n config.txt config.txt.orig
cp -n cmdline.txt cmdline.txt.orig
if ! grep -q '^enable_uart=1' config.txt; then
  printf '\n# Harambot: PL011 UART on GPIO14/15 for the servo bus, Bluetooth off; I2C for the IMU\nenable_uart=1\ndtoverlay=disable-bt\ndtparam=i2c_arm=on\n' >> config.txt
fi
if ! grep -q '^gpio=15=' config.txt; then
  # 2026-11-26: the RX line's contact through the bonnet was marginal; the internal pull-up cut touch errors ~10x
  printf '# Harambot: pull-up on the servo bus RX (GPIO15)\ngpio=15=a0,pu\n' >> config.txt
fi
sed -i 's/console=serial0,[0-9]* //' cmdline.txt
systemctl disable --now hciuart 2>/dev/null || true
systemctl disable --now serial-getty@ttyAMA0.service serial-getty@serial0.service 2>/dev/null || true
grep -q '^i2c-dev' /etc/modules || echo i2c-dev >> /etc/modules
usermod -aG dialout,i2c,gpio "$USER_NAME"
apt-get update -qq && apt-get install -y -qq i2c-tools python3-serial python3-smbus2 >/dev/null || echo "apt install failed (no internet?): rerun later"
echo "--- config.txt (tail)"; tail -4 config.txt
echo "--- cmdline.txt"; cat cmdline.txt
echo "Done. Reboot now: sudo reboot"
