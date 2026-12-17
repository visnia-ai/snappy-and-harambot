#!/bin/bash
# Run on the Mac. Install only the paired remote, preserving Harambot's existing runtime and calibration.
set -euo pipefail
cd "$(dirname "$0")"
target="harambot@${HARAMBOT_HOST:-harambot.local}"
ssh_options=(-T -oBatchMode=yes -oConnectTimeout=5 -oStrictHostKeyChecking=yes -oHostKeyAlias=harambot.local)

if [[ "${1:-}" != "--pair" ]]; then
    bundle=$(../../../.venv/bin/python -c 'import tomllib; print(tomllib.load(open("../robot.toml", "rb"))["hardware_status"].get("bundle", "../out_robot"))')
    [[ "$bundle" =~ ^\.\./out_robot[a-zA-Z0-9_]*$ ]] || { echo "Unexpected Studio bundle path." >&2; exit 1; }
    upload_module() {
        ssh "${ssh_options[@]}" "$target" "set -e
            test \"\$(hostname -s)\" = harambot
            cd ~/harambot/hardware
            umask 077
            cat > $2.new
            ../.venv/bin/python -m py_compile $2.new" < "$1"
    }
    upload_module ../hardware/phone_server.py phone_server.py
    upload_module ../hardware/harambot_runtime/studio_control.py harambot_runtime/phone_control.py
    upload_module ../hardware/harambot_runtime/controller.py harambot_runtime/phone_controller.py
    upload_module ../hardware/harambot_runtime/robot.py harambot_runtime/phone_robot.py

    ssh "${ssh_options[@]}" "$target" bash -se -- "$bundle" <<'PI'
set -eu
cd "$HOME/harambot/hardware"
test "$(hostname -s)" = harambot
test "$(id -un)" = harambot
command -v rpicam-vid >/dev/null
command -v openssl >/dev/null
command -v fuser >/dev/null
test -s "$1/robot.json" || { echo "Install the Studio policy bundle $1 first." >&2; exit 1; }
../.venv/bin/python -c 'from harambot_runtime.current_limit import CurrentLimit; from harambot_runtime.stock_wave import KeyboardWave, prepare; from studio_probe import exclusive_uart; from pose_setup_pi import torque_mismatches'
if fuser -s /dev/serial0; then
    echo "The UART is busy. Close Studio’s Hardware tab and stop any motion before installing." >&2
    exit 1
fi
mv harambot_runtime/phone_controller.py.new harambot_runtime/phone_controller.py
mv harambot_runtime/phone_robot.py.new harambot_runtime/phone_robot.py
mv harambot_runtime/phone_control.py.new harambot_runtime/phone_control.py
mv phone_server.py.new phone_server.py
../.venv/bin/python phone_server.py --pair >/dev/null
sudo -n tee /etc/systemd/system/harambot-phone.service >/dev/null <<UNIT
[Unit]
Description=Harambot iPhone remote
After=network.target

[Service]
User=harambot
WorkingDirectory=$PWD
Environment=HARAMBOT_BUNDLE=$1
ExecStart=$HOME/harambot/.venv/bin/python -B $PWD/phone_server.py
KillMode=mixed
Restart=on-failure
RestartSec=3
UMask=0077

[Install]
WantedBy=multi-user.target
UNIT
sudo -n systemctl daemon-reload
sudo -n systemctl enable harambot-phone.service
sudo -n systemctl restart harambot-phone.service
sleep 1
systemctl is-active --quiet harambot-phone.service
PI
fi
ssh "${ssh_options[@]}" "$target" 'cd ~/harambot/hardware && ../.venv/bin/python phone_server.py --pair' | swift PairingQR.swift
