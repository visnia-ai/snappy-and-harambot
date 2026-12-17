#!/bin/bash
# Run on the Mac. Copies the policy bundle robot.toml names (hardware_status.bundle) to the Pi and points the phone
# service (harambot-phone) at it. Uploads nothing else: the runtime modules and calibration on the Pi stay as they are.
# Studio's Hardware tab reads the same robot.toml line and passes the bundle per session, so it needs no install step.
# Exit codes: 0 installed (or already installed), 2 Pi unreachable, 3 Pi busy (UART in use: retry later), 1 error.
set -euo pipefail
cd "$(dirname "$0")"
target="harambot@${HARAMBOT_HOST:-harambot.local}"
ssh_options=(-T -oBatchMode=yes -oConnectTimeout=5 -oStrictHostKeyChecking=yes -oHostKeyAlias=harambot.local)

bundle=$(../../../.venv/bin/python -c 'import tomllib; print(tomllib.load(open("../robot.toml", "rb"))["hardware_status"].get("bundle", "../out_robot"))')
[[ "$bundle" =~ ^\.\./out_robot[a-zA-Z0-9_]*$ ]] || { echo "Unexpected bundle path $bundle." >&2; exit 1; }
name=${bundle#../}
test -s "../$name/robot.json" || { echo "No ../$name/robot.json here: export it first." >&2; exit 1; }

ssh "${ssh_options[@]}" "$target" true 2>/dev/null || { echo "$(date '+%F %T') $target unreachable"; exit 2; }

# Copy to a temporary folder, then move it into place, so a broken copy is never the bundle.
rsync -a --delete -e "ssh ${ssh_options[*]}" --exclude .DS_Store "../$name/" "$target:harambot/.$name.partial/"
ssh "${ssh_options[@]}" "$target" bash -se -- "$name" <<'PI'
set -eu
cd "$HOME/harambot"
test "$(hostname -s)" = harambot
# A bundle the Pi already has is never replaced: skills are updated on the Pi itself (2026-12-15: the Pi's
# out_robot_walk_lift2m_sym had newer run, posture, getup and other policies than the Mac's copy, and this script
# replaced it). Export a new folder instead.
if [ -d "$1" ] && ! diff -rq ".$1.partial" "$1" >/dev/null; then
    echo "The Pi's $1 differs from this Mac's copy; left as it is (export a new folder name):" >&2
    diff -rq ".$1.partial" "$1" 2>/dev/null | head -n 20 >&2 || true
    rm -rf ".$1.partial"
    exit 1
fi
if [ -d "$1" ]; then rm -rf ".$1.partial"; else mv ".$1.partial" "$1"; fi
./.venv/bin/python -c "import json,sys; r=json.load(open(sys.argv[1]+'/robot.json')); print('bundle', sys.argv[1], 'model', r['body_model_hash'], 'walk', r['check']['walk']['run'])" "$1"
PI

ssh "${ssh_options[@]}" "$target" bash -se -- "../$name" <<'PI'
set -eu
unit=/etc/systemd/system/harambot-phone.service
test -f "$unit" || { echo "No harambot-phone service: run ios/install.sh once." >&2; exit 1; }
if grep -qx "Environment=HARAMBOT_BUNDLE=$1" "$unit"; then
    echo "harambot-phone already runs $1"
    exit 0
fi
if fuser -s /dev/serial0; then
    echo "$(date '+%F %T') UART busy (a session or Studio's Hardware tab): not switching the phone service now" >&2
    exit 3
fi
sudo -n cp "$unit" "$unit.before-$(date +%Y%m%d-%H%M%S)"
sudo -n sed -i "s|^Environment=HARAMBOT_BUNDLE=.*|Environment=HARAMBOT_BUNDLE=$1|" "$unit"
sudo -n systemctl daemon-reload
sudo -n systemctl restart harambot-phone.service
sleep 1
systemctl is-active --quiet harambot-phone.service
echo "harambot-phone now runs $1"
PI
