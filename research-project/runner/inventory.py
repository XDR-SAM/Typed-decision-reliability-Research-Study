"""Inventory existing evidence without running training or examining neural outcomes."""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def matrix():
    # All primary models precede the generic baseline and the prespecified ablation.
    for model, key in [('laya', 'laya_ce'), ('matched_head', 'matched_head'),
                       ('modernbert', 'modernbert'), ('laya_rlcd', 'laya_rlcd')]:
        for domain in ['debt_collection', 'credit_card']:
            if model == 'laya_rlcd' and domain == 'credit_card':
                continue
            for seed in [17, 43, 101]:
                yield {'run_id': f'{domain}__{key}__{seed}', 'domain': domain,
                       'model': model, 'model_key': key, 'seed': seed,
                       'epochs': 4, 'micro_batch': 4, 'accumulation': 8,
                       'world_size': 2, 'effective_batch': 64, 'protocol_id': 'cfpb-neural-v1'}


def main():
    project = Path(__file__).resolve().parents[1]
    repo = project.parent
    output = project/'research/execution'
    output.mkdir(exist_ok=True)
    freeze = json.loads((project/'research/protocol_freeze.json').read_text())
    frozen = []
    for section in ['files', 'data_files']:
        for relative, expected in freeze[section].items():
            path = project/relative
            actual = sha256(path) if path.is_file() else None
            frozen.append({'path': relative, 'expected_sha256': expected,
                           'actual_sha256': actual,
                           'status': 'verified' if actual == expected else 'missing' if actual is None else 'mismatch'})
    artifacts = []
    for root in [project/'outputs', project/'research/gpu_execution', repo/'.release-assets']:
        if not root.exists():
            continue
        for path in sorted(root.rglob('*')):
            if path.is_file():
                # Hash processed assets and small evidence; huge source archives retain their release manifests.
                artifacts.append({'path': path.relative_to(repo).as_posix(), 'bytes': path.stat().st_size,
                                  'sha256': sha256(path),
                                  'category': 'pilot' if any(x in path.parts for x in ['models', 'predictions', 'metrics', 'figures', 'tables'])
                                  else 'neural_preparation' if 'neural_preparation' in path.parts else 'evidence_or_release'})
    runs = []
    for row in matrix():
        folder = project/'outputs/neural'/row['domain']/row['model_key']/f"seed_{row['seed']}"
        evidence = [p.name for p in folder.glob('*') if p.is_file()]
        # Existence alone is never accepted as scientific completion.
        row.update(status='unverified_artifacts' if evidence else 'missing', artifacts=evidence,
                   completed_verified=False, recoverable_checkpoint=False)
        if row['run_id'] == 'debt_collection__laya_ce__17' and not evidence:
            row.update(status='incomplete_unrecoverable_partial_epoch',
                       evidence='research/gpu_execution_log.md; no local latest.pt, best.pt or completion.json')
        runs.append(row)
    inventory = {
        'generated_at_utc': datetime.now(timezone.utc).isoformat(),
        'repository_commit': '9139ad83eddec206c0acc734c91a3e5d10c06993',
        'github_main_verified_same_commit': True,
        'protocol_id': freeze['protocol_id'], 'protocol_freeze_sha256': sha256(project/'research/protocol_freeze.json'),
        'frozen_files': frozen, 'artifacts': artifacts, 'experiments': runs,
        'completed_neural_runs_verified': 0, 'total_neural_runs': 21,
        'pilot': {'status': 'existing_completed_pilot_preserved_no_refit', 'neural_evidence': False},
        'smoke': {'status': 'completed_previously_no_repeat', 'evidence': 'research/gpu_execution/observed_smoke_results.json'},
        'kaggle_recovery': {'latest_version': 2, 'versions_observed': 2, 'kind': 'quick_saves',
                            'latest_output_file_count': 0, 'kernel_status_is_not_training_completion': True,
                            'previous_version_outputs': 'API_checked_versions_1_and_2_zero_files',
                            'related_october_scratch_notebooks': 'API_checked_both_zero_output_files'},
        'pinned_model_revisions': {
            'laya': '55cf4c4ebb4ebe31b2550e8bdf3bd21b99753851',
            'modernbert': '45bb4654a4d5aaff24dd11d4781fa46d39bf8c13',
            'laya_source': 'fa9a2a7070b1789912a49ae24603bbfb1a78b001'},
        'dependencies': {'direct_pins': 'requirements-neural.txt',
                         'complete_transitive_lock': False,
                         'historical_gpu_environment_record': 'research/gpu_execution/environment.json',
                         'current_gpu_environment_verification': 'deferred_until_storage_ready'},
        'missing': ['all_21_completed_neural_runs', 'neural_prediction_outputs', 'neural_evaluation_results',
                    'verified_off_kaggle_epoch_backup', 'actual_training_resume_test'],
    }
    (output/'research_inventory.json').write_text(json.dumps(inventory, indent=2)+'\n')
    print(json.dumps({'frozen_checks': len(frozen), 'frozen_failures': sum(x['status'] != 'verified' for x in frozen),
                      'artifact_files': len(artifacts), 'neural_completed': 0, 'neural_planned': len(runs)}))


if __name__ == '__main__':
    main()
