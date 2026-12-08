# CFPB–Laya persistent research controller

Deployment: Ubuntu ARM64 VPS, `ubuntu@cfpb-vps.example.org`, dedicated base
`/home/ubuntu/cfpb-laya-runner`. Windows SSH key: `%USERPROFILE%\.ssh\id_ed25519`.
Only dedicated research services, paths and a restricted SSH key were added.
No reboot, OS upgrade, firewall change or unrelated-service restart was performed.

Check current status:

```powershell
ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -i "$env:USERPROFILE\.ssh\id_ed25519" ubuntu@cfpb-vps.example.org "cat ~/cfpb-laya-runner/research_status.md"
```

The controller is independent of Windows, Codex, browser tabs and this chat.
`cfpb-research-controller.service` is enabled at boot and restarts on failure.
`cfpb-research-analysis.service` waits for complete domain inference, then runs
CPU postprocessing within a separate 1,500-MiB/50%-CPU limit. It waits when less
than 1,800 MiB is available. GPU work runs exclusively on Kaggle T4 x2.

**Commissioning mode is not a shutdown clearance.** The first two real segments
must prove epoch backup, verified restore, application of model/optimizer/
scheduler/GradScaler and both ranks' RNG states, then a further frozen epoch.
The controller independently runs the measured acceptance checks after that proof.
It activates the full study only if every check passes; otherwise it holds the
queue with a diagnostic. This transition also works without Codex or Windows.
The JSON acceptance record contains measured checks; scripts being present is not proof.

## Scientific identity

Frozen source: `9139ad83eddec206c0acc734c91a3e5d10c06993`, protocol `cfpb-neural-v1`.
All 62 frozen source/config/data hashes passed. Historical GPU smoke evidence is
reused; the old partial seed-17 attempt had no recoverable checkpoint and is not
a completed run. The TF-IDF pilot is preserved separately without refitting.

The immutable SQLite queue has all 21 runs. Laya-CE and matched-head precede
ModernBERT and the Debt Collection RLCD ablation. Four epochs, seeds 17/43/101,
microbatch 4, accumulation 8, effective batch 64 and two GPUs stay fixed. Original
scientific files are unchanged. Operational wrappers verify pinned initialization,
Python 3.11.16, direct dependency pins and the complete captured environment on
resumption. Scheduling uses resource/time observations, never future outcomes.

## Persistent storage and credentials

The new 50-GB Always Free Oracle block volume is mounted by UUID
`<research-volume-uuid>` at `/mnt/cfpb-research`. Combined observed
boot/block allocation is 194 GB, below the account's 200-GB free allowance.
Identity, actual capacity, fsync/read and reboot mount configuration were verified.
Large checkpoints never fall back to the root filesystem.

Active runs retain LATEST and PREVIOUS committed generations plus space for a
staged upload and a 5-GiB free reserve. Each epoch preserves latest.pt, best.pt,
validation history, initialization, complete environment and resume identity.
latest.pt contains weights, optimizer, scheduler, GradScaler and per-rank RNG.
Uploads use immutable generation names, partial files, SHA256 verification,
fsync and a manifest/pointer published last. The next epoch waits for a verified
external acknowledgement. Only superseded runner-created generations and
abandoned uncommitted uploads are eligible for controlled retention cleanup.

After verified four-epoch completion and frozen historical checkpoint selection,
selected weights and all reproducibility metadata become permanent artifacts.
Completed optimizer states are then released because no training remains to
resume. This differs from unfinished runs, which always retain two resumable
generations. No unrelated or preexisting research files are removed.

A private Standard object bucket holds selected weights up to an 18-GiB app cap,
below the observed 20-GiB free allowance. Full PUT/GET/restore SHA256 verification
passed. Remaining selected weights stay on the research volume. Private object
references are in selected_runs.json and each final artifact manifest. The scoped
archive access expires 18 May 2027. Listing/deletion and paid capacity are unused.

The Kaggle API credential and Oracle access URL remain only in protected VPS
secret files. The Kaggle worker uses the explicitly approved private account-only
`cfpb-checkpoint-access-v1` dataset for a dedicated restricted transfer key.
The UI Secret could not be retrieved by API-submitted versions, as documented in
the commissioning evidence. No credential is in notebook source or output.
The key's forced SSH command permits only constrained research artifact RPCs,
with pinned host verification, no shell, no forwarding and no arbitrary paths.

## Quota, interruption and crash handling

The installed official CLI supports authoritative `kaggle quota --format json`.
The controller refreshes account-wide remaining GPU hours and exact refreshAt
UTC timestamp every five minutes. Native quota units are used without assuming
two GPUs form pooled memory or automatically multiplying billing units.

Every submission requires a fresh balance covering at least a three-hour execution
window plus a half-hour reserve. Commissioning uses three-hour caps; full-study
training uses a quota-backed window of three to six hours, allowing multiple
unchanged epochs per job and reducing repeated environment/model downloads. Insufficient balance waits and automatically checks
again after replenishment, including weekly resets. A failed quota refresh cannot
authorize a launch using stale values. In full mode, further epochs within the
same job require an observed safe deadline/quota window; otherwise both ranks
stop at the verified epoch boundary. Inference is capped at three hours and
training never exceeds its recorded three-to-six-hour quota-backed window.

Transactional intent precedes the only submission mutation. SQLite WAL/FULL,
a unique live-job index and a controller process lock prevent duplicate jobs.
Uncertain submission outcomes and unknown remote liveness hold new launches
until reconciliation. CANCEL_REQUESTED is not considered terminal. Known quota
or runtime interruptions resume from the latest verified epoch with bounded
exponential backoff. Unknown errors, auth failures, GPU mismatch, corruption,
nonfinite loss, identity drift and disk shortage pause for investigation.

Official SSE live logs are captured in bounded snapshots without a browser.
All version identifiers, source hashes, quota observations, runtime statistics,
checkpoint receipts and terminal outputs are recorded on the VPS.

## Evaluation and outputs

Inference is gated on every required training run in a domain: 12 Debt Collection
or 9 Credit Card runs, with matched encoder initialization. The operational
inference adapter partitions the exact frozen infer.py calculation by period,
preserving model, batch size 16, precision, encoding, metadata, raw logits and
softmax probabilities. Each completed period is committed externally and skipped
on continuation. No evaluation data influences training or model retention.

The CPU service executes the unchanged frozen posthoc.py and compare.py scripts:
October temperature, November gate, independent December verification, five main
quarters and exploratory 2026 Q2, previous-quarter budgets 100/500/2000 with 20
nested draws, family-cluster paired intervals and prescribed Holm adjustment.
No model weights are refitted and null gates remain null.

Final output: `/mnt/cfpb-research/final_research_bundle`, with raw predictions,
per-run analyses, selected checkpoint references, comparisons, calibration/gates,
classwise/family sensitivities, vector/raster figures, reproducibility source,
measured Technical Results and Discussion, checksums and completion manifest.
Until COMPLETE.json exists, the bundle is incomplete. Current progress and all
failed/deferred work remain visible in the status files and SQLite database.

Required live files at the VPS base: research_status.md, job_state.sqlite,
execution_log.jsonl, quota_status.json and artifact_manifest.json. Secrets are
excluded from reports, checksums and the final bundle. See evidence/ for actual
commissioning outcomes; never infer success from this README.

## Windows monitor

The Windows runner and monitor are in [windows/](windows/). The repository-root command opens the dashboard using the local runtime directory. A clean checkout needs the existing selected-run catalog, metadata, verified reference predictions, and Python environments under `research/execution/runtime/local-rtx2060/` inside the project. The transfer settings example is [transfer-config.example.json](windows/transfer-config.example.json).
