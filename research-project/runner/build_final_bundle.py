"""Bundle measured frozen results, descriptive figures and technical discussion."""
import argparse,hashlib,json,os,shutil,sqlite3,time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from checkpoint_store import atomic_json,digest
from inventory import matrix
from selected_store import catalog,verify_selected
from prediction_store import manifest


def link(source,destination):
    destination.parent.mkdir(parents=True,exist_ok=True)
    if destination.exists():
        if digest(source)!=digest(destination):raise RuntimeError('Bundle destination mismatch; refusing overwrite')
    else:os.link(source,destination)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--project',type=Path,required=True);parser.add_argument('--base',type=Path,required=True)
    args=parser.parse_args();project=args.project;base=args.base
    out=Path('/mnt/cfpb-research/final_research_bundle');out.mkdir(exist_ok=True)
    if (out/'COMPLETE.json').exists():return
    specs=list(matrix());records=catalog(base);metrics=[];classes=[];gates=[];contrasts=[];reliability=[];curves=[]
    db=sqlite3.connect(base/'job_state.sqlite');db.row_factory=sqlite3.Row
    runs=[dict(r) for r in db.execute('SELECT * FROM jobs ORDER BY priority')]
    attempts=[json.loads(r[0]) for r in db.execute('SELECT record FROM gpu_jobs ORDER BY created_at')];db.close()
    if len(runs)!=21 or any(r['state']!='complete_verified' for r in runs):raise RuntimeError('All 21 frozen runs required before final bundle')
    for spec in specs:
        run=spec['run_id'];verify_selected(base,records[run]);raw=manifest(run)
        folder=project/'outputs/neural'/spec['domain']/spec['model_key']/f"seed_{spec['seed']}"
        post=folder/'posthoc'
        if not json.loads((post/'complete.json').read_text())['complete']:raise RuntimeError('Incomplete frozen posthoc result')
        for name,record in raw['files'].items():link(Path(record['path']),out/'raw_predictions'/run/name)
        for file in post.iterdir():
            if file.is_file():link(file,out/'analyses'/run/file.name)
        for name,record in records[run]['metadata'].items():link(Path(record['path']),out/'checkpoints'/run/name)
        atomic_json(out/'checkpoints'/run/'permanent_artifact.json',records[run])
        met=pd.read_csv(post/'metrics.csv');met['domain']=spec['domain'];met['model']=spec['model_key'];met['seed']=spec['seed'];metrics.append(met)
        pc=pd.read_csv(post/'per_class.csv');pc['domain']=spec['domain'];pc['model']=spec['model_key'];pc['seed']=spec['seed'];classes.append(pc)
        for name,collection in [('reliability',reliability),('risk_coverage',curves)]:
            frame=pd.read_csv(post/(name+'.csv'));frame['domain']=spec['domain'];frame['model']=spec['model_key'];frame['seed']=spec['seed'];collection.append(frame)
        gates.append({**spec,'gate':json.loads((post/'frozen_gate.json').read_text()),
                      'temperature':json.loads((post/'frozen_temperature.json').read_text()),
                      'verification':json.loads((post/'december_verification.json').read_text())})
    tables=out/'tables';tables.mkdir(exist_ok=True);figures=out/'figures';figures.mkdir(exist_ok=True)
    all_metrics=pd.concat(metrics,ignore_index=True);all_metrics.to_csv(tables/'quarterly_metrics_all_seeds_and_arms.csv',index=False)
    pd.concat(classes,ignore_index=True).to_csv(tables/'classwise_metrics_all_seeds_and_arms.csv',index=False)
    atomic_json(tables/'calibration_and_confidence_gates.json',gates)
    fixed=all_metrics[(all_metrics.arm=='frozen')&(all_metrics.subset=='operational')]
    summary=fixed.groupby(['domain','model','period'])[['accuracy','macro_f1','nll','ece','brier']].agg(['mean','std'])
    summary.to_csv(tables/'quarterly_comparison_three_seed_mean_sd.csv')
    # Standard static vector and high-resolution raster figures, no new fits or
    # outcome-driven model filtering. Show every model and planned quarter.
    plt.rcParams.update({'font.size':10,'savefig.dpi':300,'figure.constrained_layout.use':True})
    for domain in ['debt_collection','credit_card']:
        rows=fixed[fixed.domain==domain];fig,axes=plt.subplots(2,2,figsize=(11,7))
        for axis,metric in zip(axes.flat,['macro_f1','nll','ece','brier']):
            for model,group in rows.groupby('model'):
                values=group.groupby('period')[metric].agg(['mean','std']).sort_index()
                x=np.arange(len(values));axis.errorbar(x,values['mean'],yerr=values['std'].fillna(0),marker='o',capsize=3,label=model)
                axis.set_xticks(x,values.index,rotation=30);axis.set_ylabel(metric);axis.grid(alpha=.2)
            axis.axvspan(4.5,5.5,color='grey',alpha=.12)
        axes.flat[0].legend(fontsize=8);fig.suptitle(domain.replace('_',' ').title()+' — frozen calibration; mean ± SD across 3 seeds')
        fig.savefig(figures/(domain+'_quarterly_comparison.pdf'));fig.savefig(figures/(domain+'_quarterly_comparison.png'));plt.close(fig)
        source=project/'outputs/neural'/domain/'paired_contrasts.json';link(source,tables/(domain+'_paired_contrasts.json'))
        value=json.loads(source.read_text());contrasts.append(value)
        for label,collection in [('reliability',reliability),('risk_coverage',curves)]:
            detailed=pd.concat(collection,ignore_index=True)
            detailed=detailed[(detailed.domain==domain)&(detailed.arm=='frozen')&(detailed.subset=='operational')]
            if label=='reliability':detailed=detailed[detailed.kind=='equal_width']
            fig,axes=plt.subplots(2,3,figsize=(12,7))
            for axis,period in zip(axes.flat,sorted(detailed.period.unique())):
                for model,group in detailed[detailed.period==period].groupby('model'):
                    if label=='reliability':
                        group=group.copy();group['weighted_accuracy']=group.accuracy*group.n;group['weighted_confidence']=group.mean_confidence*group.n
                        bins=group.groupby('bin')[['n','weighted_accuracy','weighted_confidence']].sum()
                        axis.plot(bins.weighted_confidence/bins.n,bins.weighted_accuracy/bins.n,marker='.',label=model)
                    else:
                        for j,(_,seed_rows) in enumerate(group.groupby('seed')):
                            axis.plot(seed_rows.coverage,seed_rows.risk,alpha=.65,label=model if j==0 else None)
                if label=='reliability':axis.plot([0,1],[0,1],'k--',linewidth=.7)
                axis.set_title(period+(' (exploratory)' if period=='2026Q2' else ''));axis.set_xlabel('Confidence' if label=='reliability' else 'Coverage')
                axis.set_ylabel('Accuracy' if label=='reliability' else 'Selective risk');axis.grid(alpha=.2)
            axes.flat[0].legend(fontsize=7);fig.suptitle(domain.replace('_',' ').title()+' — frozen '+label.replace('_',' '))
            fig.savefig(figures/(domain+'_'+label+'.pdf'));fig.savefig(figures/(domain+'_'+label+'.png'));plt.close(fig)
    for metric in ['nll','ece','macro_f1']:
        rows=all_metrics[(all_metrics.subset=='operational')&(all_metrics['draw'].isna())]
        values=rows.groupby(['domain','model','arm','period'])[metric].mean()
        values.to_csv(tables/(metric+'_fixed_versus_rolling_summary.csv'))
    statistical_rows=[]
    for comparison in contrasts:
        endpoints={'primary_Laya_minus_matched_frozen_NLL':comparison['primary_Laya_minus_matched_frozen_NLL'],**comparison['secondary']}
        for endpoint,result in endpoints.items():
            statistical_rows.append({'domain':comparison['domain'],'endpoint':endpoint,'difference':result['difference'],
                'lower_95':result['interval_95'][0],'upper_95':result['interval_95'][1],
                'centered_bootstrap_p':result['centered_bootstrap_p'],'holm_p':result.get('holm_p'),
                'equal_quarter_weighting':True,'training_seed_count':3})
    pd.DataFrame(statistical_rows).to_csv(tables/'paired_statistical_comparisons.csv',index=False)
    all_metrics[all_metrics.subset=='operational'].groupby(['domain','model','arm','period'])[['nll','ece','macro_f1']].agg(['mean','std']).to_csv(tables/'maintenance_budget_descriptive_summary.csv')
    # Template-family analyses already use the frozen operational, strict-novel
    # and pilot-novel subsets. Preserve their complete per-seed contrasts.
    all_metrics[all_metrics.subset.isin(['operational','strict_novel','pilot_novel'])].to_csv(tables/'template_family_sensitivity.csv',index=False)
    lines=['# Technical Results and Discussion','',
           'Protocol: cfpb-neural-v1. All 21 prespecified four-epoch runs and all required domain analyses completed.',
           'Training used exactly two separate Tesla T4 devices, microbatch 4 per device, accumulation 8, effective batch 64, seeds 17/43/101.',
           'Epoch selection used historical validation macro-F1, then NLL, then earliest epoch. Future outcomes did not select models.',
           '', '## Primary paired results','']
    for value in contrasts:
        result=value['primary_Laya_minus_matched_frozen_NLL'];lo,hi=result['interval_95']
        lines.append(f"{value['domain']}: Laya minus matched-head frozen NLL = {result['difference']:.6f}, 95% family-cluster bootstrap interval [{lo:.6f}, {hi:.6f}], centered bootstrap p = {result['centered_bootstrap_p']:.6g}. Negative values favor Laya for this endpoint.")
    unavailable=sum(g['gate']['threshold'] is None for g in gates);verified=sum(g['verification'].get('verified',False) for g in gates)
    lines += ['', '## Calibration and confidence gates','',
              f'{unavailable} of 21 runs had no qualifying November gate. {verified} of 21 runs passed independent December verification. No threshold criteria were loosened and no December threshold was reselected.',
              'October temperature estimates, November candidate grids, December verification and every quarterly class-conditional confidence result are preserved in analyses/.',
              'Fixed and previous-quarter recalibration include the prespecified 100, 500 and 2,000-label budgets with 20 nested draws. No weights were refitted.',
              '', '## Interpretation and limitations','',
              'The paired NLL contrasts above address the registered primary comparison. Secondary comparisons include matched-head macro-F1, ModernBERT NLL, rolling versus frozen Laya NLL, and the Debt Collection RLCD ablation, with the frozen Holm adjustment.',
              'Tables retain every seed, model, quarter, subset and maintenance draw. Figure error bars describe between-seed SD; inferential intervals are in the paired statistical tables.',
              'This is a retrospective temporal replay. Debt Collection future TF-IDF pilot outcomes had previously been inspected; neural outcomes were gated on complete domain training. Credit Card provides the additional domain.',
              'Template families are a dependence proxy, not verified independent consumers. Label budgets assume idealized immediate prior-quarter label availability. Actual publication delays were not observed.',
              '2026 Q2 is exploratory and is shaded in the quarterly figures. Main temporal comparisons use 2025 Q1 through 2026 Q1. Three seeds are not a probability ensemble.',
              '', '## Reproducibility','',
              'See REPRODUCE.md, run_manifest.json, checksums.json and each checkpoints/*/permanent_artifact.json. Completed TF-IDF pilot artifacts remain under pilot/, separate from neural predictions.']
    (out/'Technical_Results_and_Discussion.md').write_text('\n\n'.join(lines)+'\n')
    (out/'REPRODUCE.md').write_text('Frozen source commit: 9139ad83eddec206c0acc734c91a3e5d10c06993\nProtocol: cfpb-neural-v1\nRun source is preserved in code/; frozen hashes in evidence/.\nSelected model references use private OCI object keys or persistent VPS paths; credentials are intentionally excluded.\nExecute src.neural.posthoc per run, then src.neural.compare per domain using the recorded pinned CPU packages. GPU inference uses the recorded exact environment and frozen selected checkpoints.\nRaw logits and probabilities are in raw_predictions/. No model fitting is part of recalibration.\n')
    for source_root,target_root in [(base/'code',out/'code'),(base/'evidence',out/'evidence')]:
        target_root.mkdir(exist_ok=True)
        for source in source_root.rglob('*'):
            if source.is_file() and '__pycache__' not in source.parts:
                target=target_root/source.relative_to(source_root);target.parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(source,target)
    atomic_json(out/'run_manifest.json',{'protocol_id':'cfpb-neural-v1','complete':True,'runs':runs,
                                       'selected_checkpoints':records,'incomplete_failed_or_deferred':[],
                                       'execution_attempts':attempts,
                                       'failed_or_interrupted_attempts':[{'job_id':r['job_id'],'run_id':r['run_id'],'version':r.get('version'),
                                           'state':r['state'],'reason':r.get('failure',r.get('validation_error'))}
                                           for r in attempts if r['state'] not in ['verified_segment','verified_inference_segment']],
                                       'scientific_results_invented':False,'finished_at_unix':time.time()})
    checks=[{'path':str(p.relative_to(out)),'bytes':p.stat().st_size,'sha256':digest(p)}
            for p in sorted(out.rglob('*')) if p.is_file() and p.name not in ['checksums.json','COMPLETE.json']]
    atomic_json(out/'checksums.json',checks)
    atomic_json(out/'COMPLETE.json',{'complete':True,'verified_runs':21,'checksums_sha256':digest(out/'checksums.json'),'finished_at_unix':time.time()})


if __name__=='__main__':main()
