#!/bin/bash
set -euo pipefail
base=/home/ubuntu/cfpb-laya-runner
test "$(hostname)" = "${CFPB_VPS_HOSTNAME:?Set the expected VPS hostname}"
test "$(uname -m)" = aarch64
test -x "$base/runtime/bin/python"
test ! -e /etc/systemd/system/cfpb-research-controller.service
mkdir -p "$base/code" "$base/final_research_bundle" "$base/evidence"
chmod 700 "$base" "$base/secrets"
"$base/runtime/bin/python" - "$base" <<'PY'
import sys
from pathlib import Path
p=Path(sys.argv[1])/'secrets/kaggle.env'
p.write_bytes(p.read_bytes().replace(bytes([13]), b''))
p.chmod(0o600)
PY
"$base/runtime/bin/python" -m py_compile "$base"/code/*.py
"$base/runtime/bin/python" "$base/code/controller.py" --base "$base" --once > "$base/evidence/initial_preflight.json"
sudo -n systemd-analyze verify "$base/code/cfpb-research-controller.service"
sudo -n install -m 644 "$base/code/cfpb-research-controller.service" /etc/systemd/system/cfpb-research-controller.service
sudo -n systemctl daemon-reload
sudo -n systemctl enable --now cfpb-research-controller.service
sudo -n systemctl is-enabled cfpb-research-controller.service
sudo -n systemctl is-active cfpb-research-controller.service
