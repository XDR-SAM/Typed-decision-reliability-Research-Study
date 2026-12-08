#!/bin/bash
set -euo pipefail
base=/home/ubuntu/cfpb-laya-runner
mountpoint=/mnt/cfpb-research
# This serial was observed after attaching the newly created Always Free volume.
serial=${CFPB_RESEARCH_VOLUME_SERIAL:?Set the dedicated volume serial}
device=/dev/disk/by-id/scsi-3${serial}
test "$(hostname)" = "${CFPB_VPS_HOSTNAME:?Set the expected VPS hostname}"
test -b "$device"
resolved=$(readlink -f "$device")
test "$resolved" != /dev/sda
test "$(lsblk -dn -o SERIAL "$resolved" | tr -d ' ')" = "$serial"
test "$(sudo -n blockdev --getsize64 "$resolved")" = 53687091200
test "$(lsblk -nr -o NAME "$resolved" | wc -l)" = 1
test -z "$(lsblk -dn -o MOUNTPOINTS "$resolved" | tr -d ' ')"
test ! -e "$base/evidence/volume_initialized.json"
test ! -e "$mountpoint"
signatures=$(sudo -n wipefs --no-act --noheadings "$resolved")
test -z "$signatures"
if sudo -n blkid -p "$resolved" > "$base/evidence/new_volume_blkid_before.txt" 2>&1; then
  echo 'Refusing to format a device with an existing filesystem/signature' >&2
  exit 1
fi
test "$(sudo -n dd if="$resolved" bs=1048576 count=1 status=none | sha256sum | cut -d' ' -f1)" = 30e14955ebf1352266dc2ff8067e68104607e750abb9d3b36582b8af909fcb58
sudo -n mkfs.ext4 -m 1 -L cfpb-research "$resolved"
uuid=$(sudo -n blkid -s UUID -o value "$resolved")
test -n "$uuid"
sudo -n mkdir -m 755 "$mountpoint"
sudo -n mount -o nodev,nosuid "UUID=$uuid" "$mountpoint"
test "$(findmnt -n -o UUID --target "$mountpoint")" = "$uuid"
sudo -n mkdir -m 700 "$mountpoint/store" "$mountpoint/staging" "$mountpoint/selected" "$mountpoint/tests"
sudo -n chown ubuntu:ubuntu "$mountpoint/store" "$mountpoint/staging" "$mountpoint/selected" "$mountpoint/tests"
sudo -n cat /etc/fstab > "$base/evidence/fstab_before_research_volume.txt"
if grep -q "[[:space:]]$mountpoint[[:space:]]" /etc/fstab; then
  echo 'Unexpected existing mount entry; refusing to modify fstab' >&2
  exit 1
fi
printf 'UUID=%s %s ext4 defaults,nodev,nosuid,nofail,x-systemd.device-timeout=10s 0 2\n' "$uuid" "$mountpoint" | sudo -n tee -a /etc/fstab >/dev/null
sudo -n findmnt --verify --tab-file /etc/fstab > "$base/evidence/fstab_validation.txt" 2>&1
# Exercise persistent write/fsync/read without touching any research or existing data.
"$base/runtime/bin/python" - "$base" "$mountpoint" "$uuid" "$serial" <<'PY'
import hashlib,json,os,shutil,sys,time
from pathlib import Path
base,root=map(Path,sys.argv[1:3])
data=os.urandom(8*1024*1024)
p=root/'tests/volume_persistence.bin'
with p.open('xb') as f:
    f.write(data); f.flush(); os.fsync(f.fileno())
assert hashlib.sha256(p.read_bytes()).digest()==hashlib.sha256(data).digest()
record={'mountpoint':str(root),'filesystem_uuid':sys.argv[3],'device_serial':sys.argv[4],
        'size_bytes':53687091200,'free_bytes':shutil.disk_usage(root).free,
        'persistent_fstab_entry':True,'test_file':str(p),'test_sha256':hashlib.sha256(data).hexdigest(),
        'write_fsync_read_verified':True,'checkpoint_training_resume_verified':False,
        'created_at_unix':time.time(),'initialization_scope':'only_new_blank_Always_Free_volume'}
(base/'evidence/volume_initialized.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(record,indent=2))
PY
df -hT "$mountpoint" /
