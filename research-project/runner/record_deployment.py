"""Record factual deployment evidence, without reading credential values into reports."""
import json
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from deployment_settings import CHECKPOINT_HOST, KAGGLE_OWNER

base = Path(sys.argv[1]).resolve()
import sqlite3
if (base/'job_state.sqlite').exists():
    with sqlite3.connect(base/'job_state.sqlite') as connection:
        mode=connection.execute("SELECT value FROM settings WHERE key='execution_mode'").fetchone()
        if mode and mode[0]!='preflight_only':
            raise SystemExit('Historical preflight recorder disabled after commissioning; live quota/evidence must not be overwritten.')
quota = {
    'remaining_hours': 29+55/60, 'displayed_balance': '29h 55m available of 30h',
    'total_displayed_hours': 30, 'source': 'Authenticated Kaggle account menu in Chrome',
    'observed_date_local': '2026-11-18', 'timezone': 'Asia/Dhaka',
    'observation_note': 'UI observation on 18 November 2026 Asia/Dhaka, before 2026-11-17 19:25:39 UTC',
    'observation_checked_before_utc': '2026-11-17T19:25:39+00:00',
    'recorded_at_utc': datetime.now(timezone.utc).isoformat(),
    'observed_at_utc': None, 'reset_at_utc': None, 'weekly_reset_exact_schedule_verified': False,
    'automated_balance_endpoint_verified': False, 'safe_to_authorize_gpu_submission': False,
    'quota_unit_accounting': 'Kaggle account display; do not assume device-hours or automatic two-GPU multiplier',
    'remaining_balance_must_be_refreshed_before_launch': True}
(base/'quota_status.json').write_text(json.dumps(quota, indent=2)+'\n')
probe_path = base/'commissioning_probe.json'
if probe_path.exists():
    probe = json.loads(probe_path.read_text())
    match = re.search(r'Kernel version (\d+)', probe.get('submit_output', ''))
    if probe.get('version') is None and match:
        probe['version'] = int(match[1])
        probe_path.write_text(json.dumps(probe, indent=2)+'\n')
audit = {
    'recorded_at_utc': datetime.now(timezone.utc).isoformat(),
    'ssh_destination': f'ubuntu@{CHECKPOINT_HOST}' if CHECKPOINT_HOST else None, 'hostname': subprocess.check_output(['hostname'], text=True).strip(),
    'architecture': subprocess.check_output(['uname', '-m'], text=True).strip(),
    'root_disk': dict(zip(['total_bytes','used_bytes','free_bytes'], shutil.disk_usage('/'))),
    'mounted_data_volumes_found': False, 'standard_object_store_config_found': False,
    'outbound_github': 'HTTPS verified', 'outbound_kaggle': 'authenticated API calls verified',
    'system_python_changed': False, 'OS_upgrade_or_reboot': False,
    'unrelated_services_restarted': False, 'firewall_modified': False,
    'GPU_jobs_submitted': [], 'CPU_api_probe': f'{KAGGLE_OWNER}/cfpb-controller-api-probe-20261118/1',
    'actual_checkpoint_backup_restore_training_resume_verified': False,
    'full_autonomous_research_workflow_implemented': False}
(base/'evidence/vps_audit.json').write_text(json.dumps(audit, indent=2)+'\n')
(base/'final_research_bundle/README.md').write_text(
    '# Incomplete CFPB–Laya research bundle\n\n'
    'No completed neural results exist. The run manifest records all 21 blocked/deferred runs.\n'
    'See ../research_status.md, ../artifact_manifest.json and ../code/README.md for blockers, evidence and continuation steps.\n'
    'Existing CPU TF-IDF pilot results remain separate in the original repository and pilot release.\n')
print('Quota observation, VPS evidence, CPU probe version and incomplete-bundle notice recorded.')
