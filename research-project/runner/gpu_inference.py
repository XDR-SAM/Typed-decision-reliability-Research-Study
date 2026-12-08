"""Resumable period partition of the frozen infer.py algorithm.

The model, encoding, batch size, precision, periods, columns and probability
calculation match frozen src/neural/infer.py. Only period scheduling and durable
output transfer are added. No outcomes are used for scheduling or selection.
"""
import argparse,json,os,time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from checkpoint_client import CheckpointClient
from gpu_segment import sha


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--job',type=Path,required=True)
    args=parser.parse_args();job=json.loads(args.job.read_text())
    from src.utils import ROOT
    from src.neural.protocol import load_config,labels_for,read_rows,verify_freeze
    from src.neural.models import build_adapter,load_tokenizer
    from src.neural.encoding import encode_row,collate
    from src.neural.environment import check_environment
    from src.neural.infer import require_completed
    check_environment();verify_freeze();require_completed(job['domain'])
    if torch.cuda.device_count()!=2 or any(torch.cuda.get_device_name(i)!='Tesla T4' for i in range(2)):
        raise RuntimeError('Exactly two Tesla T4 GPUs required')
    client=CheckpointClient(os.environ['CFPB_TRANSFER_KEY'],os.environ['CFPB_TRANSFER_HOSTS'])
    existing=client.request({'operation':'prediction_manifest','run_id':job['run_id']})['manifest']
    cfg=load_config(job['model']);labels=labels_for(job['domain']);net=build_adapter(cfg,len(labels))
    out=ROOT/'outputs/neural'/job['domain']/cfg['model_key']/f"seed_{job['seed']}"
    checkpoint=torch.load(out/'best.pt',map_location='cpu',weights_only=False)
    if checkpoint['labels']!=labels:raise ValueError('Frozen label order mismatch')
    net.load_state_dict(checkpoint['model']);net.to('cuda');net.eval()
    tok=load_tokenizer();df=read_rows(job['domain']);cfgp=load_config()
    periods=['validation','2024Q4']+cfgp['future_quarters']+cfgp['exploratory_quarters']
    durations=[];finished=[]
    for period in periods:
        name=f'raw_{period}.csv.gz'
        if name in existing['files']:continue
        # Never begin another period unless the observed operational window is
        # sufficient. A killed partial period is recomputed, never overwritten.
        if durations and time.time()+max(durations)*1.8+300>job['deadline_unix']:break
        began=time.time();g=df[(df.period==period)&df.included].copy()
        items=[encode_row(tok,r,labels,cfg['model_key']) for r in g.to_dict('records')]
        results=[]
        with torch.inference_mode():
            for batch in DataLoader(items,batch_size=16,collate_fn=lambda b:collate(b,tok.pad_token_id)):
                batch.pop('label');batch={k:v.to('cuda') for k,v in batch.items()}
                with torch.autocast('cuda',dtype=torch.float16):z=net(**batch)
                results.extend(z.float().cpu().numpy())
        z=np.asarray(results);p=torch.softmax(torch.from_numpy(z),-1).numpy()
        meta=[x for x in ['complaint_id','date','period','role','issue','family','novel_family','family_representative',
                          'strict_novel_family','calibration_role_eligible','exact_seen_debt_domain'] if x in g]
        predictions=g[meta].copy()
        predictions['state_tokens']=[x['state_tokens'] for x in items]
        predictions['used_state_tokens']=[x['used_state_tokens'] for x in items]
        for k in range(len(labels)):
            predictions[f'z_{k}']=z[:,k];predictions[f'p_raw_{k}']=p[:,k]
        target=out/name
        if target.exists():raise RuntimeError('Do not overwrite existing raw results')
        predictions.to_csv(target,index=False)
        response=client.request({'operation':'prediction_put','run_id':job['run_id'],'name':name,
                                'bytes':target.stat().st_size,'sha256':sha(target)},source=target)
        if response['sha256']!=sha(target):raise RuntimeError('Prediction commit checksum mismatch')
        finished.append(name);durations.append(time.time()-began)
        print('EXTERNAL_RAW_PREDICTIONS_VERIFIED',period,flush=True)
    manifest=client.request({'operation':'prediction_manifest','run_id':job['run_id']})['manifest']
    result={'inference_segment_complete':True,'inference_complete':len(manifest['files'])==len(periods),
            'prediction_manifest':manifest,'new_periods':finished,
            'selected_weights_sha256':sha(out/'best.pt'),'period_seconds':durations}
    Path('/kaggle/working/inference_result.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':main()
