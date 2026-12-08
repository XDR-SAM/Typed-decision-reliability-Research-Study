"""Evaluate frozen checkpoints on one Windows GPU, with local period receipts."""

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import sys
import time
from zipfile import BadZipFile

from local_state import (PROJECT, ROOT as LOCAL, keep_damaged, read_json as read,
                         read_status, sha256 as sha, sync_file, write_json as write)

REFERENCE = 'debt_collection__laya_ce__17'
CATALOG = LOCAL/'selected_runs.json'
BATCH = 16
CHUNK_ROWS = 1024

os.environ.setdefault('HF_HOME', str(LOCAL/'hf-cache'))
os.environ.setdefault('HF_HUB_DISABLE_IMPLICIT_TOKEN', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('MPLBACKEND', 'Agg')
sys.path.insert(0, str(PROJECT))

import numpy as np
import pandas as pd
import torch
from src.neural.encoding import collate, encode_row
from src.neural.environment import check_environment
from src.neural.models import FixedHead, TypedHead, load_tokenizer
from src.neural.protocol import labels_for, load_config, read_rows, verify_freeze


def identity(run):
    if not re.fullmatch(r'(debt_collection|credit_card)__(laya_ce|matched_head|modernbert|laya_rlcd)__(17|43|101)', run):
        raise ValueError(f'Unexpected experiment name: {run}')
    return run.split('__')


def path_for(run):
    domain, model, seed = identity(run)
    return LOCAL/'outputs/neural'/domain/model/f'seed_{seed}'


def periods():
    config = load_config()
    return ['validation', '2024Q4', *config['future_quarters'], *config['exploratory_quarters']]


def verify(path, record):
    if path.stat().st_size != record['bytes'] or sha(path) != record['sha256']:
        raise RuntimeError(f'SHA-256 or byte count mismatch: {path.name}')


def wait_for_weight(run):
    path = LOCAL/'weights'/run/'best.pt'
    if path.exists():
        return
    print(f'WAITING FOR VERIFIED WEIGHT {run}', flush=True)
    deadline = time.monotonic() + 4 * 3600
    while not path.exists():
        if time.monotonic() >= deadline:
            raise TimeoutError(f'Download has not finished for {run}. Resume transfer before restarting.')
        time.sleep(15)


def import_reference():
    folder = path_for(REFERENCE)
    folder.mkdir(parents=True, exist_ok=True)
    record = read(LOCAL/'reference/manifest.json')
    files = record['files']
    if record['run_id'] != REFERENCE or set(files) != {f'raw_{q}.csv.gz' for q in periods()}:
        raise RuntimeError('Kaggle reference manifest does not match the frozen periods')
    for name, info in files.items():
        sample = LOCAL/'reference'/name
        verify(sample, info)
        target = folder/name
        if not target.exists():
            temporary = target.with_suffix('.part')
            shutil.copyfile(sample, temporary)
            verify(temporary, info)
            temporary.replace(target)
        verify(target, info)
    write(folder/'local_receipts.json', {'run_id': REFERENCE, 'device': 'Kaggle T4', 'files': files})


def build_from_config(model, labels):
    from huggingface_hub import snapshot_download
    from laya.common import build_model
    from transformers import AutoConfig, AutoModel

    cfg = load_config('laya' if model == 'laya_ce' else model)
    if model == 'modernbert':
        conf = AutoConfig.from_pretrained(cfg['model_id'], revision=cfg['revision'], reference_compile=False)
        encoder = AutoModel.from_config(conf, attn_implementation='sdpa', torch_dtype=torch.float32)
        return FixedHead(encoder, len(labels))
    path = Path(snapshot_download(cfg['model_id'], revision=cfg['revision'],
                                  allow_patterns=['rl_agent_config.json', 'encoder/config.json']))
    decision = build_model(read(path/'rl_agent_config.json'), encoder_dir=str(path/'encoder'), pretrained=False)
    decision.encoder.config.reference_compile = False
    return TypedHead(decision) if cfg['family'] == 'typed' else FixedHead(decision.encoder, len(labels))


def load_model(run, record):
    domain, model, _ = identity(run)
    labels = labels_for(domain)
    path = LOCAL/'weights'/run/'best.pt'
    verify(path, record)
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    if checkpoint['labels'] != labels:
        raise RuntimeError('Selected checkpoint label order differs from the frozen protocol')
    # The verified study checkpoint supplies the complete state dictionary.
    # The same pinned architecture can be instantiated without downloading unused starting weights.
    net = build_from_config(model, labels)
    net.load_state_dict(checkpoint['model'], strict=True)
    del checkpoint
    return net.eval().to('cuda'), labels


def forward(net, tokenizer, items):
    outputs = []
    with torch.inference_mode():
        for index in range(0, len(items), BATCH):
            batch = collate(items[index:index+BATCH], tokenizer.pad_token_id)
            batch.pop('label')
            batch = {key: value.to('cuda') for key, value in batch.items()}
            with torch.autocast('cuda', dtype=torch.float16):
                result = net(**batch)
            outputs.extend(result.float().cpu().numpy())
    return np.asarray(outputs)


def check_models():
    tokenizer = load_tokenizer()
    labels = labels_for('debt_collection')
    length = load_config()['max_total_tokens']
    for model in ('laya_ce', 'matched_head', 'modernbert'):
        net = build_from_config(model, labels).eval().to('cuda')
        # Laya skips parameter initialization when building from config alone.
        # Fill the synthetic model before checking shapes and attention memory.
        with torch.no_grad():
            for parameter in net.parameters():
                parameter.fill_(0.001)
        item = {'input_ids': [tokenizer.cls_token_id] * length, 'attention_mask': [1] * length,
                'state_mask': [1] * length, 'marker_pos': list(range(len(labels))),
                'marker_mask': [True] * len(labels), 'qtype': 0, 'label': 0}
        torch.cuda.reset_peak_memory_stats()
        output = forward(net, tokenizer, [item] * BATCH)
        if output.shape != (BATCH, len(labels)) or not np.isfinite(output).all():
            raise RuntimeError(f'Unexpected CUDA output for {model}')
        peak = torch.cuda.max_memory_reserved() / 2**20
        print(f'VERIFIED MODEL MEMORY {model}: batch {BATCH}, {length} tokens, {peak:.0f} MiB reserved', flush=True)
        del net
        torch.cuda.empty_cache()


def probe(run, catalog):
    domain, model, _ = identity(run)
    net, labels = load_model(run, catalog[run])
    tokenizer = load_tokenizer()
    frame = read_rows(domain)
    g = frame[(frame.period == 'validation') & frame.included].copy()
    # Include the start and every tenth original batch so padding and FP16
    # inference match the same part of the reference evaluation.
    starts = list(range(0, min(len(g)-BATCH+1, BATCH*160), BATCH*10))
    positions = np.concatenate([np.arange(i, i+BATCH) for i in starts])
    sample = g.iloc[positions]
    encode_start = time.monotonic()
    items = [encode_row(tokenizer, row, labels, model) for row in sample.to_dict('records')]
    encode_seconds = time.monotonic()-encode_start
    # A separate longest-input batch establishes the memory bound at 512 tokens.
    long_batch = sorted(items, key=lambda row: row['used_state_tokens'], reverse=True)[:BATCH]
    if not long_batch:
        raise RuntimeError('No validation rows available for the memory check')
    torch.cuda.reset_peak_memory_stats()
    forward(net, tokenizer, long_batch)
    start = time.monotonic()
    logits = forward(net, tokenizer, items)
    seconds = time.monotonic()-start
    if not np.isfinite(logits).all():
        raise RuntimeError('Nonfinite local logits')
    report = {'gpu': torch.cuda.get_device_name(), 'run': run, 'rows': len(sample), 'batch': BATCH,
              'long_batch_total_tokens_max':max(len(row['input_ids']) for row in long_batch),
              'gpu_rows_per_second': len(sample)/seconds,
              'rows_per_second_with_encoding': len(sample)/(encode_seconds+seconds),
              'peak_allocated_mib': torch.cuda.max_memory_allocated()/2**20,
              'peak_reserved_mib': torch.cuda.max_memory_reserved()/2**20}
    if run == REFERENCE:
        path = path_for(REFERENCE)/'raw_validation.csv.gz'
        saved = pd.read_csv(path, dtype={'complaint_id': str}).set_index('complaint_id')
        reference = saved.loc[sample.complaint_id, [f'z_{i}' for i in range(len(labels))]].to_numpy()
        delta = np.abs(logits-reference)
        report.update(top1_matches=int(np.sum(logits.argmax(1) == reference.argmax(1))),
                      max_abs_logit_difference=float(delta.max()), median_abs_difference=float(np.median(delta)))
        report['parity_passed'] = report['top1_matches'] == len(sample) and bool(np.allclose(logits, reference, atol=.03, rtol=.005))
    write(LOCAL/f'probe-{run}.json', report)
    print(json.dumps(report), flush=True)
    if run == REFERENCE and not report['parity_passed']:
        raise RuntimeError('The reference comparison needs review before local test results can be used')


def chunked_forward(net, tokenizer, rows, labels, run, quarter, folder, checkpoint):
    cache = folder/'.chunks'/quarter
    cache.mkdir(parents=True, exist_ok=True)
    index = cache/'layout.json'
    identity_hash = sha(PROJECT/'research/protocol_freeze.json')
    layout = {'checkpoint': checkpoint, 'freeze': identity_hash, 'rows': len(rows),
              'batch': BATCH, 'chunk_rows': CHUNK_ROWS}
    if index.exists() and read_status(index) != layout:
        keep_damaged(cache)
        cache.mkdir()
    if not index.exists():
        write(index, layout)
    predictions = []
    for start in range(0, len(rows), CHUNK_ROWS):
        end = min(start + CHUNK_ROWS, len(rows))
        part = cache/f'{start:08d}-{end:08d}.npz'
        data = read_chunk(part, end-start, len(labels)) if part.exists() else None
        if data is None:
            if part.exists():
                keep_damaged(part)
            items = [encode_row(tokenizer, row, labels, run.split('__')[1])
                     for row in rows.iloc[start:end].to_dict('records')]
            logits = forward(net, tokenizer, items)
            if not np.isfinite(logits).all():
                raise RuntimeError(f'Nonfinite local logits for {run} {quarter}')
            tokens = np.asarray([[x['state_tokens'], x['used_state_tokens']] for x in items])
            data = (logits, tokens)
            temporary = part.with_suffix('.part')
            with temporary.open('wb') as stream:
                np.savez(stream, logits=logits, tokens=tokens)
                stream.flush()
                os.fsync(stream.fileno())
            temporary.replace(part)
        predictions.append(data)
        write(LOCAL/'inference_progress.json', {
            'run': run, 'period': quarter, 'saved_rows': end, 'total_rows': len(rows),
        })
    return np.concatenate([x[0] for x in predictions]), np.concatenate([x[1] for x in predictions])


def read_chunk(path, rows, labels):
    try:
        with np.load(path, allow_pickle=False) as chunk:
            logits, tokens = chunk['logits'], chunk['tokens']
    except (OSError, ValueError, EOFError, BadZipFile, KeyError):
        return None
    if logits.shape == (rows, labels) and tokens.shape == (rows, 2) and np.isfinite(logits).all():
        return logits, tokens
    return None


def evaluate_run(run, catalog, tokenizer):
    domain, model, _ = identity(run)
    folder = path_for(run)
    folder.mkdir(parents=True, exist_ok=True)
    manifest = folder/'local_receipts.json'
    state = read(manifest) if manifest.is_file() else {
        'run_id': run, 'checkpoint_sha256': catalog[run]['sha256'],
        'device': torch.cuda.get_device_name(), 'batch': BATCH, 'precision': 'autocast_fp16', 'files': {},
    }
    if state['run_id'] != run or state['checkpoint_sha256'] != catalog[run]['sha256']:
        raise RuntimeError('Local outputs belong to a different run or checkpoint')
    if state.get('committing'):
        name, info = state.pop('committing')
        target = folder/name
        temporary = target.with_suffix('.part')
        candidate = target if target.exists() else temporary
        try:
            verify(candidate, info)
        except (FileNotFoundError, RuntimeError):
            if candidate.exists():
                keep_damaged(candidate)
        else:
            if candidate == temporary:
                temporary.replace(target)
            state['files'][name] = info
        write(manifest, state)
    for file, receipt in list(state['files'].items()):
        try:
            verify(folder/file, receipt)
        except (FileNotFoundError, RuntimeError):
            if (folder/file).exists():
                keep_damaged(folder/file)
            del state['files'][file]
            write(manifest, state)
    pending = [q for q in periods() if f'raw_{q}.csv.gz' not in state['files']]
    if not pending:
        return
    net, labels = load_model(run, catalog[run])
    df = read_rows(domain)
    for quarter in pending:
        target = folder/f'raw_{quarter}.csv.gz'
        temporary = target.with_suffix('.part')
        if target.exists():
            keep_damaged(target)
        start = time.monotonic()
        g = df[(df.period == quarter) & df.included].copy()
        print(f'PREDICTING {run} {quarter} {len(g)} rows', flush=True)
        logits, tokens = chunked_forward(net, tokenizer, g, labels, run, quarter, folder, state['checkpoint_sha256'])
        probabilities = torch.softmax(torch.from_numpy(logits), -1).numpy()
        wanted = ('complaint_id','date','period','role','issue','family','novel_family','family_representative',
                  'strict_novel_family','calibration_role_eligible','exact_seen_debt_domain')
        predictions = g[[key for key in wanted if key in g]].copy()
        predictions['state_tokens'] = tokens[:,0]
        predictions['used_state_tokens'] = tokens[:,1]
        for j in range(len(labels)):
            predictions[f'z_{j}'] = logits[:,j]
            predictions[f'p_raw_{j}'] = probabilities[:,j]
        predictions.to_csv(temporary, index=False, compression='gzip')
        sync_file(temporary)
        info = {'bytes': temporary.stat().st_size, 'sha256': sha(temporary), 'rows': len(g), 'seconds': time.monotonic()-start}
        state['committing'] = [target.name, info]
        write(manifest, state)
        temporary.replace(target)
        del state['committing']
        state['files'][target.name] = info
        write(manifest, state)
        print(f'VERIFIED LOCAL {run} {quarter} {info["rows"]} rows {info["seconds"]:.1f}s', flush=True)
    del net
    torch.cuda.empty_cache()


def analysis(run):
    from src.neural import posthoc
    folder = path_for(run)
    state = read(folder/'local_receipts.json')
    for quarter in periods():
        filename = f'raw_{quarter}.csv.gz'
        verify(folder/filename, state['files'][filename])
    post = folder/'posthoc'
    complete = post/'complete.json'
    required = [post/name for name in ('metrics.csv', 'per_class.csv', 'frozen_temperature.json')]
    if read_status(complete).get('complete') and all(path.is_file() and path.stat().st_size for path in required):
        return
    if complete.exists():
        keep_damaged(complete)
    domain, model, seed = identity(run)
    posthoc.ROOT = LOCAL
    def commit(path, value):
        if path == complete:
            for output in post.glob('*.csv'):
                sync_file(output)
        write(path, value)
    posthoc.dump_json = commit
    sys.argv = ['posthoc', '--domain', domain, '--model-key', model, '--seed', seed]
    print(f'CALIBRATING {run}', flush=True)
    posthoc.main()
    print(f'VERIFIED ANALYSIS {run}', flush=True)


def compare_domains():
    from src.neural import compare
    compare.ROOT = LOCAL
    compare.dump_json = write
    for domain in ('debt_collection', 'credit_card'):
        target = LOCAL/'outputs/neural'/domain/'paired_contrasts.json'
        if target.exists():
            record = read_status(target)
            if not record:
                keep_damaged(target)
            else:
                if record['domain'] != domain or record['training_seeds'] != load_config()['seeds']:
                    raise RuntimeError(f'Unexpected paired comparison results: {target}')
                continue
        sys.argv = ['compare', '--domain', domain]
        print(f'COMPARING {domain}', flush=True)
        compare.main()
        print(f'VERIFIED PAIRED COMPARISONS {domain}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--probe', metavar='RUN')
    parser.add_argument('--analysis-only', metavar='RUN')
    parser.add_argument('--run', action='append')
    parser.add_argument('--wait-for-weights', action='store_true')
    parser.add_argument('--check-cuda', action='store_true')
    args = parser.parse_args()
    if args.check_cuda:
        check_environment()
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA is unavailable in the isolated research environment')
        value = (torch.ones(1, device='cuda') + 1).item()
        print(f'VERIFIED CUDA {torch.__version__} {torch.cuda.get_device_name()}: {value}', flush=True)
        check_models()
        return
    verify_freeze()
    check_environment()
    import_reference()
    catalog = read(CATALOG)
    if len(catalog) != 21 or not all(x['completion']['complete'] for x in catalog.values()):
        raise RuntimeError('Expected 21 verified selected weights')
    initializations = {}
    for run, record in catalog.items():
        path = LOCAL/'metadata'/run/'initialization.json'
        verify(path, record['metadata'][path.name])
        initializations[run] = read(path)['encoder_sha256']
    for domain in ('debt_collection', 'credit_card'):
        for seed in load_config()['seeds']:
            if initializations[f'{domain}__laya_ce__{seed}'] != initializations[f'{domain}__matched_head__{seed}']:
                raise RuntimeError(f'Different Laya and matched encoder initialization for {domain}, seed {seed}')
    if args.analysis_only:
        analysis(args.analysis_only)
        return
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable in the isolated research environment')
    if args.probe:
        if args.wait_for_weights:
            wait_for_weight(args.probe)
        probe(args.probe, catalog)
        return
    report = LOCAL/f'probe-{REFERENCE}.json'
    if not report.is_file() or not read(report).get('parity_passed'):
        raise RuntimeError('Run the Laya reference parity check before creating study outputs')
    analysis(REFERENCE)
    tokenizer = load_tokenizer()
    for run in args.run or sorted(catalog):
        if run == REFERENCE:
            continue
        if args.wait_for_weights:
            wait_for_weight(run)
        evaluate_run(run, catalog, tokenizer)
        analysis(run)
    if not args.run:
        compare_domains()


if __name__ == '__main__':
    main()
