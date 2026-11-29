"""E13: neural-only score fusion over frozen checkpoints (no training).

Run from the project root: python -m semantic_code_search.ensemble --device cuda
The previously inspected test snapshot is used for an exploratory comparison.
"""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .benchmark import frozen
from .baselines.tfidf import TfidfCodeSearch
from .data import ROOT, file_hash, load_snapshot, write_json
from .device import get_device
from .evaluation import encode, ranking, synchronize
from .experiments import write_csv
from .model import create_model
from .tokenization import load_tokenizer


def fuse(matrices, method):
    """Each matrix scores exactly the same queries and candidate order."""
    matrices = np.stack(matrices).astype(np.float64)
    if not np.isfinite(matrices).all():
        raise ValueError('Non-finite scores')
    if method == 'mean_cosine':
        return matrices.mean(axis=0)
    if method == 'mean_zscore':
        mean = matrices.mean(axis=2, keepdims=True)
        std = matrices.std(axis=2, keepdims=True)
        return ((matrices - mean) / np.maximum(std, 1e-12)).mean(axis=0)
    if method == 'rrf60':
        order = np.argsort(-matrices, axis=2, kind='stable')
        ranks = np.empty_like(order)
        np.put_along_axis(ranks, order, np.broadcast_to(np.arange(1, matrices.shape[2]+1), order.shape), axis=2)
        return (1.0 / (60 + ranks)).mean(axis=0)
    raise ValueError(method)


def collect(root, selection, pairs, device, batch_size):
    ids = [p['id'] for p in pairs]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate candidate IDs')
    queries, codes = [p['query'] for p in pairs], [p['code'] for p in pairs]
    tok = load_tokenizer(root/'artifacts/tokenizer.json')
    matrices, configs, timing = {}, {}, {}
    for rid in selection['final']:
        ck = torch.load(root/'results/runs'/rid/'best.pt', map_location='cpu', weights_only=True)
        cfg = ck['config']
        if ck['tokenizer_sha256'] != file_hash(root/'artifacts/tokenizer.json'):
            raise ValueError('Checkpoint tokenizer mismatch: '+rid)
        model = create_model(tok, cfg).to(device)
        model.load_state_dict(ck['model_state_dict'])
        synchronize(device); start = perf_counter()
        cv = encode(model, tok, codes, cfg['code_length'], device, batch_size)
        qv = encode(model, tok, queries, cfg['query_length'], device, batch_size)
        matrices[rid] = (qv @ cv.T).numpy()
        synchronize(device); timing[rid] = perf_counter()-start
        configs[rid] = cfg
        print(f'  {rid}: {len(pairs)} queries, {timing[rid]:.2f}s', flush=True)
        del model, ck, cv, qv
    return matrices, configs, timing


def candidates_for(configs):
    all_ids = list(configs)
    qa = [r for r,c in configs.items() if c.get('augmentation', 0) > 0 and not c.get('hard_negatives')]
    vanilla = [r for r,c in configs.items() if not c.get('augmentation') and not c.get('hard_negatives')]
    if len(all_ids)!=6 or len(qa)!=3 or len(vanilla)!=3 or any(c['train_size']!=100000 for c in configs.values()):
        raise ValueError('Expected three vanilla and three QA frozen 100k checkpoints')
    return [(name, method, ids) for name, ids in [('all6',all_ids),('qa3',qa),('vanilla3',vanilla)]
            for method in ('mean_cosine','mean_zscore','rrf60')]


def run(root=ROOT, device=None, batch_size=32):
    root = Path(root); device = torch.device(device) if device else get_device()
    selection = frozen(root)
    out = root/'results/evaluation/ensemble'
    if batch_size<1: raise ValueError('batch size must be positive')
    if not selection.get('improvement_selected'): raise ValueError('No final improvement checkpoints')
    if len(set(selection['final'])) != 6: raise ValueError('Expected six final checkpoints')
    rows = []
    def measure(split, name, scores, model_ids, method, pairs, group=''):
        metrics, ranks, order = ranking(scores, [[i] for i in range(len(pairs))])
        rows.append(dict(split=split, model=name, group=group, method=method, members=len(model_ids),
                         run_ids=';'.join(model_ids), **metrics))
        print(f'  {name:32s} MRR={metrics["mrr"]:.4f} R@1={metrics["recall_at_1"]:.4f} R@5={metrics["recall_at_5"]:.4f} R@10={metrics["recall_at_10"]:.4f}', flush=True)
        return metrics, ranks, order

    print('Validation: encoding frozen models', flush=True)
    val = load_snapshot(root, 'validation')
    matrices, configs, val_times = collect(root, selection, val, device, batch_size)
    variants = candidates_for(configs)
    measure('validation','TF-IDF',TfidfCodeSearch(val).scores([p['query'] for p in val]), [], 'tfidf', val)
    for rid,cfg in configs.items():
        measure('validation',rid,matrices[rid],[rid],'single',val,'qa' if cfg['augmentation'] else 'vanilla')
    results = []
    for group, method, ids in variants:
        metrics, _, _ = measure('validation',group+' / '+method,fuse([matrices[i] for i in ids],method),ids,method,val,group)
        results.append((metrics['mrr'],group,method,ids))
    # Deterministic tie-break: predefined candidate order, not test metrics.
    best_mrr, group, method, members = max(results,key=lambda r:r[0])
    selected = dict(group=group,method=method,run_ids=members,validation_mrr=best_mrr,
                    protocol='select by validation MRR only; compare on previously inspected E09 test (exploratory)',
                    manifest_sha256=selection['manifest_sha256'], checkpoint_sha256={r:selection['checkpoint_sha256'][r] for r in members})
    write_csv(out/'validation_metrics.csv', rows)
    write_json(out/'selection.json',selected)
    print(f'Frozen ensemble: {group} / {method}',flush=True)
    del matrices, val

    print('Test: encoding frozen models (exploratory)',flush=True)
    test = load_snapshot(root,'test')
    matrices, _, test_times = collect(root, selection, test, device, batch_size)
    tfidf = TfidfCodeSearch(test).scores([p['query'] for p in test])
    base, _, _ = measure('test','TF-IDF',tfidf,[],'tfidf',test)
    for rid,cfg in configs.items():
        measure('test',rid,matrices[rid],[rid],'single',test,'qa' if cfg['augmentation'] else 'vanilla')
    ens_scores = fuse([matrices[i] for i in members],method)
    ens, ranks, order = measure('test','Neural Ensemble',ens_scores,members,method,test,group)
    write_csv(out/'metrics.csv',rows)
    write_csv(out/'test_metrics.csv',[r for r in rows if r['split']=='test'])
    write_json(out/'predictions.json',[dict(query=p['query'],relevant_ids=[p['id']],rank=r,
                   top5=[dict(id=test[int(j)]['id'],score=float(ens_scores[i,j])) for j in ranked[:5]])
                   for i,(p,r,ranked) in enumerate(zip(test,ranks,order))])
    write_json(out/'timing.json',dict(device=str(device),batch_size=batch_size,validation_encoding_seconds=val_times,
                   test_encoding_seconds=test_times,scope='batched query and code encoding plus similarity matrix; not single-query latency'))
    print(f'Test MRR delta vs TF-IDF: {ens["mrr"]-base["mrr"]:+.4f}',flush=True)
    print('Saved',out,flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device',choices=['cpu','cuda','mps'])
    parser.add_argument('--batch-size',type=int,default=32)
    args = parser.parse_args()
    run(device=args.device,batch_size=args.batch_size)


if __name__ == '__main__':
    main()
