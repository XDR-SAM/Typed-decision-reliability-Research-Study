#!/bin/bash
set -euo pipefail
base=/home/ubuntu/cfpb-laya-runner
mountpoint=/mnt/cfpb-research
uuid=${CFPB_RESEARCH_VOLUME_UUID:?Set the dedicated filesystem UUID}
serial=${CFPB_RESEARCH_VOLUME_SERIAL:?Set the dedicated volume serial}
test "$(hostname)" = "${CFPB_VPS_HOSTNAME:?Set the expected VPS hostname}"
test "$(sudo -n blkid -s UUID -o value /dev/disk/by-id/scsi-3${serial})" = "$uuid"
test "$(findmnt -rn -o SOURCE --target "$mountpoint")" = /dev/sdb
test "$(findmnt -rn -o TARGET --target "$mountpoint")" = "$mountpoint"
test "$(lsblk -dn -o SERIAL /dev/sdb | tr -d ' ')" = "$serial"
for folder in store staging selected tests; do
    sudo -n mkdir -p -m 700 "$mountpoint/$folder"
    sudo -n chown ubuntu:ubuntu "$mountpoint/$folder"
done
if ! grep -q "UUID=$uuid[[:space:]]$mountpoint[[:space:]]" /etc/fstab; then
    test "$(grep -c "[[:space:]]$mountpoint[[:space:]]" /etc/fstab || true)" = 0
    sudo -n cat /etc/fstab > "$base/evidence/fstab_before_research_volume.txt"
    printf 'UUID=%s %s ext4 defaults,nodev,nosuid,nofail,x-systemd.device-timeout=10s 0 2\n' "$uuid" "$mountpoint" | sudo -n tee -a /etc/fstab >/dev/null
fi
sudo -n findmnt --verify --tab-file /etc/fstab > "$base/evidence/fstab_validation.txt" 2>&1
"$base/runtime/bin/python" - "$base" "$mountpoint" "$uuid" "$serial" <<'PY'
import hashlib,json,os,shutil,sys,time
from pathlib import Path
base,root=map(Path,sys.argv[1:3])
p=root/'tests/volume_persistence.bin'
if not p.exists():
    with p.open('xb') as f:
        f.write(os.urandom(8*1024*1024)); f.flush(); os.fsync(f.fileno())
data=p.read_bytes()
assert len(data)==8*1024*1024
record={'mountpoint':str(root),'filesystem_uuid':sys.argv[3],'device_serial':sys.argv[4],
        'size_bytes':53687091200,'free_bytes':shutil.disk_usage(root).free,
        'persistent_fstab_entry':True,'test_file':str(p),'test_sha256':hashlib.sha256(data).hexdigest(),
        'write_fsync_read_verified':True,'checkpoint_training_resume_verified':False,
        'created_at_unix':time.time(),'initialization_scope':'only_new_blank_Always_Free_volume'}
(base/'evidence/volume_initialized.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(record,indent=2))
PY
df -hT "$mountpoint" /
