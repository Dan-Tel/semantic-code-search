"""E14: frozen neural ensemble with token-window code chunking (no training)."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .benchmark import frozen
from .baselines.tfidf import TfidfCodeSearch
from .data import ROOT, file_hash, load_snapshot, read_json, write_json
from .device import get_device
from .evaluation import encode, ranking, synchronize
from .experiments import write_csv
from .model import create_model
from .tokenization import load_tokenizer

# All candidates are fixed before running validation; alpha weights the max chunk.
METHODS = ('prefix', 'mean_chunks', 'max_chunks', 'prefix_max_25', 'prefix_max_50')


def windows(ids, length):
    """Content IDs only. Keep the original prefix, add 50%-overlap windows.

    Anchor the last full window at the end to avoid very short trailing fragments.
    """
    if length < 2:
        raise ValueError('Content window must have at least two tokens')
    if len(ids) <= length:
        return [ids]
    end = len(ids) - length
    starts = list(range(0, end + 1, length // 2))
    if starts[-1] != end:
        starts.append(end)
    return [ids[s:s+length] for s in starts]


def prepare_chunks(tokenizer, codes, max_length):
    backend = tokenizer.backend
    backend.no_padding()
    backend.no_truncation()
    chunks, counts = [], []
    for start in range(0, len(codes), 64):
        encoded = backend.encode_batch(codes[start:start+64], add_special_tokens=False)
        for e in encoded:
            parts = windows(e.ids, max_length - 2)
            counts.append(len(parts))
            chunks.extend([tokenizer.cls_token_id, *p, tokenizer.sep_token_id] for p in parts)
    return chunks, np.asarray(counts, dtype=np.int64)


@torch.inference_mode()
def encode_chunks(model, tokenizer, chunks, device, batch_size):
    model.eval()
    out = []
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start:start+batch_size]
        width = max(map(len, batch))
        ids = torch.full((len(batch), width), tokenizer.pad_token_id, dtype=torch.long)
        mask = torch.zeros_like(ids)
        for i, row in enumerate(batch):
            ids[i, :len(row)] = torch.tensor(row, dtype=torch.long)
            mask[i, :len(row)] = 1
        out.append(model(ids.to(device), mask.to(device)).float().cpu())
    return torch.cat(out)


def pool_scores(scores, counts):
    """Reduce contiguous chunk scores to one score per original function."""
    counts = np.asarray(counts, dtype=np.int64)
    if scores.ndim != 2 or len(counts) == 0 or np.any(counts < 1) or counts.sum() != scores.shape[1]:
        raise ValueError('Invalid chunk score layout')
    starts = np.r_[0, np.cumsum(counts)[:-1]]
    prefix = scores[:, starts]
    mean = np.add.reduceat(scores, starts, axis=1) / counts[None, :]
    maximum = np.maximum.reduceat(scores, starts, axis=1)
    return {'prefix': prefix, 'mean_chunks': mean, 'max_chunks': maximum,
            'prefix_max_25': .75 * prefix + .25 * maximum,
            'prefix_max_50': .50 * prefix + .50 * maximum}


def ensemble_scores(root, selection, members, pairs, device, batch_size):
    tok = load_tokenizer(root/'artifacts/tokenizer.json')
    codes = [p['code'] for p in pairs]
    queries = [p['query'] for p in pairs]
    if len({p['id'] for p in pairs}) != len(pairs):
        raise ValueError('Duplicate candidate IDs')
    totals, times, layouts = {}, {}, {}
    for rid in members:
        ck = torch.load(root/'results/runs'/rid/'best.pt', map_location='cpu', weights_only=True)
        if ck['tokenizer_sha256'] != file_hash(root/'artifacts/tokenizer.json'):
            raise ValueError('Checkpoint tokenizer mismatch: '+rid)
        cfg = ck['config']
        length = cfg['code_length']
        if length not in layouts:
            layouts[length] = prepare_chunks(tok, codes, length)
        chunks, counts = layouts[length]
        model = create_model(tok, cfg).to(device)
        model.load_state_dict(ck['model_state_dict'])
        synchronize(device); start = perf_counter()
        cv = encode_chunks(model, tok, chunks, device, batch_size)
        qv = encode(model, tok, queries, cfg['query_length'], device, batch_size)
        # Use blocks of queries to bound memory if code contains many windows.
        # Pool within each model before averaging model scores (E13 mean cosine).
        for offset in range(0, len(pairs), 128):
            raw = (qv[offset:offset+128] @ cv.T).numpy()
            if not np.isfinite(raw).all():
                raise ValueError('Non-finite scores: '+rid)
            for method, values in pool_scores(raw, counts).items():
                if method not in totals:
                    totals[method] = np.zeros((len(pairs), len(pairs)), dtype=np.float64)
                totals[method][offset:offset+len(values)] += values / len(members)
        synchronize(device); times[rid] = perf_counter()-start
        print(f'  {rid}: {len(pairs)} functions, {len(chunks)} chunks, {times[rid]:.2f}s', flush=True)
        del model, ck, cv, qv
    stats = {str(length): dict(functions=len(counts), chunks=int(counts.sum()),
                multi_chunk_functions=int((counts > 1).sum()), max_chunks_per_function=int(counts.max()),
                content_window=length-2, stride=(length-2)//2) for length, (_, counts) in layouts.items()}
    return totals, times, stats


def run(root=ROOT, device=None, batch_size=32):
    root = Path(root)
    device = torch.device(device) if device else get_device()
    if batch_size < 1:
        raise ValueError('batch size must be positive')
    selection = frozen(root)
    e13 = read_json(root/'results/evaluation/ensemble/selection.json')
    members = e13['run_ids']
    if (e13['group'] != 'all6' or e13['method'] != 'mean_cosine' or len(members) != 6
        or set(members) != set(selection['final'])
        or e13['manifest_sha256'] != selection['manifest_sha256']
        or any(e13['checkpoint_sha256'][r] != selection['checkpoint_sha256'][r] for r in members)):
        raise ValueError('Expected unchanged E13 all6 / mean_cosine selection')
    out = root/'results/evaluation/chunking'
    rows = []
    def measure(split, method, scores, pairs):
        metrics, ranks, order = ranking(scores, [[i] for i in range(len(pairs))])
        rows.append(dict(split=split, method=method, **metrics))
        print(f'  {method:24s} MRR={metrics["mrr"]:.4f} R@1={metrics["recall_at_1"]:.4f} '
              f'R@5={metrics["recall_at_5"]:.4f} R@10={metrics["recall_at_10"]:.4f}', flush=True)
        return metrics, ranks, order

    print('Validation: frozen ensemble with code chunking', flush=True)
    val = load_snapshot(root, 'validation')
    scores, vt, vs = ensemble_scores(root, selection, members, val, device, batch_size)
    measure('validation', 'TF-IDF', TfidfCodeSearch(val).scores([p['query'] for p in val]), val)
    results = [(measure('validation', m, scores[m], val)[0]['mrr'], m) for m in METHODS]
    # Prefix is first: ties favor no change. Never choose a method on test.
    best_mrr, method = max(results, key=lambda x: x[0])
    chosen = dict(method=method, validation_mrr=best_mrr, run_ids=members,
                  manifest_sha256=selection['manifest_sha256'], checkpoint_sha256=e13['checkpoint_sha256'],
                  protocol='validation MRR selection; previously inspected E09/E13 test is exploratory',
                  chunking='original BPE IDs; 50% overlap; last window end-anchored; pool per model then mean across models')
    write_csv(out/'validation_metrics.csv', rows)
    write_json(out/'selection.json', chosen)
    print(f'Frozen chunking method: {method}', flush=True)
    del val, scores

    print('Test: frozen selected method (exploratory)', flush=True)
    test = load_snapshot(root, 'test')
    scores, tt, ts = ensemble_scores(root, selection, members, test, device, batch_size)
    baseline, _, _ = measure('test', 'TF-IDF', TfidfCodeSearch(test).scores([p['query'] for p in test]), test)
    prefix, _, _ = measure('test', 'prefix', scores['prefix'], test)
    if method == 'prefix':
        final, ranks, order = ranking(scores[method], [[i] for i in range(len(test))])
    else:
        final, ranks, order = measure('test', method, scores[method], test)
    write_csv(out/'metrics.csv', rows)
    write_csv(out/'test_metrics.csv', [r for r in rows if r['split']=='test'])
    write_json(out/'predictions.json', [dict(query=p['query'], relevant_ids=[p['id']], rank=r,
            top5=[dict(id=test[int(j)]['id'], score=float(scores[method][i,j])) for j in ranked[:5]])
            for i,(p,r,ranked) in enumerate(zip(test,ranks,order))])
    write_json(out/'timing.json',dict(device=str(device),batch_size=batch_size,validation_seconds=vt,test_seconds=tt,
               validation_layout=vs,test_layout=ts,scope='batched encoding, similarities and pooling; excludes token window preparation and model loading; not single-query latency'))
    print(f'Test MRR delta vs TF-IDF: {final["mrr"]-baseline["mrr"]:+.4f}', flush=True)
    print(f'Test MRR delta vs E13 prefix: {final["mrr"]-prefix["mrr"]:+.4f}', flush=True)
    print('Saved', out, flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=['cpu','cuda','mps'])
    parser.add_argument('--batch-size', type=int, default=32)
    args = parser.parse_args()
    run(device=args.device, batch_size=args.batch_size)


if __name__ == '__main__':
    main()
