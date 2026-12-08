"""Collect completed local results into paper tables, figures, and a manifest."""

import argparse
import os
import shutil
import time

from local_state import BUNDLE, ROOT, keep_damaged, read_json, read_status, run_output, sha256, sync_file, write_json


DOMAINS = ('debt_collection', 'credit_card')
SCORES = ('accuracy', 'macro_f1', 'nll', 'ece', 'brier')
os.environ.setdefault('MPLBACKEND', 'Agg')


def ready(root, runs):
    comparisons = [read_status(root/'outputs/neural'/d/'paired_contrasts.json') for d in DOMAINS]
    return (all('primary_Laya_minus_matched_frozen_NLL' in record for record in comparisons)
            and all(read_status(run_output(run, root)/'posthoc/complete.json').get('complete') for run in runs))


def build(root=ROOT, bundle=BUNDLE):
    import pandas as pd
    import matplotlib.pyplot as plt

    runs = read_json(root/'selected_runs.json')
    if not ready(root, runs):
        raise RuntimeError('Wait for all calibration and both paired comparisons.')
    existing = read_status(bundle/'COMPLETE.json')
    if existing.get('complete'):
        if all((bundle/name).is_file() and sha256(bundle/name) == digest
               for name, digest in existing.get('sha256', {}).items()) and existing.get('sha256'):
            return
    if bundle.exists():
        keep_damaged(bundle)
    work = bundle.with_name(bundle.name+'.part')
    work.mkdir(exist_ok=True)
    tables = work/'tables'
    figures = work/'figures'
    tables.mkdir(exist_ok=True)
    figures.mkdir(exist_ok=True)
    metrics, classes, provenance, gates = [], [], [], []
    for run in sorted(runs):
        domain, model, seed = run.split('__')
        folder = run_output(run, root)
        post = folder/'posthoc'
        for filename, collection in [('metrics.csv', metrics), ('per_class.csv', classes)]:
            collection.append(pd.read_csv(post/filename).assign(domain=domain, model=model, seed=int(seed)))
        gates.append({'run': run, 'temperature': read_json(post/'frozen_temperature.json'),
                      'gate': read_json(post/'frozen_gate.json'),
                      'verification': read_json(post/'december_verification.json')})
        provenance.append({'run': run, 'checkpoint_sha256': runs[run]['sha256'],
                           'prediction_receipt': read_json(folder/'local_receipts.json')})

    all_metrics = pd.concat(metrics, ignore_index=True)
    all_metrics.to_csv(tables/'all_quarterly_metrics.csv', index=False)
    pd.concat(classes, ignore_index=True).to_csv(tables/'all_classwise_metrics.csv', index=False)
    write_json(tables/'calibration_and_gates.json', gates)
    fixed = all_metrics[(all_metrics.arm == 'frozen') & (all_metrics.subset == 'operational')]
    keys = ['domain', 'model', 'period']
    summary = fixed.groupby(keys)[list(SCORES)].agg(['mean', 'std'])
    summary.columns = [f'{score}_{stat}' for score, stat in summary.columns]
    summary.reset_index().to_csv(tables/'quarterly_three_seed_summary.csv', index=False)
    before_after = all_metrics[(all_metrics.subset == 'operational') & all_metrics.arm.isin(['raw', 'frozen'])]
    before_after.groupby([*keys, 'arm'])[list(SCORES)].mean().reset_index().to_csv(
        tables/'before_after_calibration.csv', index=False)

    contrasts = []
    for domain in DOMAINS:
        source = root/'outputs/neural'/domain/'paired_contrasts.json'
        shutil.copyfile(source, tables/f'{domain}_paired_contrasts.json')
        paired = read_json(source)
        primary = 'primary_Laya_minus_matched_frozen_NLL'
        for endpoint, result in {primary: paired[primary], **paired['secondary']}.items():
            lower, upper = result['interval_95']
            contrasts.append({'domain': domain, 'endpoint': endpoint, 'difference': result['difference'],
                              'lower_95': lower, 'upper_95': upper, 'p': result['centered_bootstrap_p'],
                              'holm_p': result.get('holm_p')})

        fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout='constrained')
        for axis, (score, label) in zip(axes.flat, [('macro_f1', 'Macro F1'), ('nll', 'NLL'),
                                                  ('ece', 'ECE'), ('brier', 'Brier score')]):
            for model, frame in fixed[fixed.domain == domain].groupby('model'):
                stats = frame.groupby('period')[score].agg(['mean', 'std'])
                axis.errorbar(stats.index, stats['mean'], yerr=stats['std'].fillna(0),
                              marker='o', capsize=3, label=model)
            axis.set_ylabel(label)
            axis.tick_params(axis='x', labelrotation=25)
            axis.grid(alpha=0.2)
        axes.flat[0].legend(fontsize=8)
        fig.suptitle(f'{domain.replace("_", " ").title()} — frozen calibration, mean ± SD across seeds')
        fig.savefig(figures/f'{domain}_quarterly.png', dpi=300)
        fig.savefig(figures/f'{domain}_quarterly.pdf')
        plt.close(fig)

    pd.DataFrame(contrasts).to_csv(tables/'paired_statistical_comparisons.csv', index=False)
    write_json(work/'run_manifest.json', {'runs': provenance, 'paper_figures': 'figures', 'paper_tables': 'tables'})
    (work/'README.md').write_text(
        '# CFPB research results\n\n'
        '- Start with `tables/quarterly_three_seed_summary.csv` and `tables/paired_statistical_comparisons.csv`.\n'
        '- `tables/` has per-run calibration, quarterly metrics, and classwise metrics.\n'
        '- `figures/` has the two domain plots in PNG and PDF.\n'
        '- `run_manifest.json` records the weight and prediction checksums and the inference device for each run.\n'
        '- The source predictions and per-run analyses are under `../outputs/neural/`.\n'
        '- The 2026Q2 quarter is exploratory. Plot error bars describe variation across seeds.\n', encoding='utf-8')
    checksums = {}
    for path in work.rglob('*'):
        if path.is_file() and path.name not in ('COMPLETE.json', 'COMPLETE.json.part'):
            sync_file(path)
            checksums[path.relative_to(work).as_posix()] = sha256(path)
    write_json(work/'COMPLETE.json', {'complete': True, 'runs': len(runs), 'sha256': checksums})
    work.replace(bundle)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--wait', action='store_true')
    args = parser.parse_args()
    runs = read_json(ROOT/'selected_runs.json')
    if args.wait:
        print('Waiting for test, calibration, and paired comparisons.', flush=True)
        while not ready(ROOT, runs):
            time.sleep(15)
    build()
    print(f'PAPER RESULTS READY {BUNDLE}', flush=True)


if __name__ == '__main__':
    main()
