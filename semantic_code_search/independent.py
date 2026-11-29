"""E17: a new, disjoint sample of the pinned official CodeSearchNet test split.
Frozen E15 inference only; no training or selection on E17.
"""
import argparse
from pathlib import Path
from time import perf_counter
import numpy as np
import torch

from .benchmark import frozen
from .baselines.tfidf import TfidfCodeSearch
from .chunking import METHODS as CHUNK_METHODS
from .data import (ROOT, code_key, query_key, create_pair, file_hash,
                   load_snapshot, read_json, write_json)
from .device import get_device
from .evaluation import ranking
from .experiments import write_csv
from .final_robustness import collect
from .query_expansion import PROMPT, METHODS, api, get_variants

SAMPLE_SEED = 2027
SAMPLE_SIZE = 1000


def exclusions(root):
    ids, codes, queries, earlier_repos, old_test_repos = set(), set(), set(), set(), set()
    for split in ('train', 'validation', 'test'):
        rows = load_snapshot(root, split)
        for p in rows:
            ids.add(p['id']); codes.add(code_key(p['code'])); queries.add(query_key(p['query']))
            if p['repository']:
                (old_test_repos if split == 'test' else earlier_repos).add(p['repository'])
        del rows
    # Also exclude exact matches to previously evaluated rewritten robustness queries.
    path = root/'results/robustness_labels.json'
    if path.exists():
        for p in read_json(path):
            for field in ('original', 'paraphrased', 'conversational', 'low_lexical_overlap'):
                if p.get(field): queries.add(query_key(p[field]))
    return ids, codes, queries, earlier_repos, old_test_repos


def select_pairs(examples, excluded, count):
    ids, codes, queries, earlier_repos, old_test_repos = excluded
    ids, codes, queries = set(ids), set(codes), set(queries)
    rows = []; stats = dict(scanned=0, invalid=0, repository_overlap=0, duplicate=0)
    for i, example in enumerate(examples):
        stats['scanned'] += 1
        p = create_pair(example, i)
        if p is None or not p['repository']:
            stats['invalid'] += 1; continue
        if p['repository'] in earlier_repos:
            stats['repository_overlap'] += 1; continue
        ck, qk = code_key(p['code']), query_key(p['query'])
        if p['id'] in ids or ck in codes or qk in queries:
            stats['duplicate'] += 1; continue
        rows.append(p); ids.add(p['id']); codes.add(ck); queries.add(qk)
        if len(rows) == count: break
    if len(rows) != count:
        raise ValueError(f'Only {len(rows)} eligible pairs for {count} requested; no evaluation performed. {stats}')
    stats['repositories'] = len({p['repository'] for p in rows})
    stats['pairs_from_old_test_repositories'] = sum(p['repository'] in old_test_repos for p in rows)
    return rows, stats


def verify_pairs(rows, excluded, count):
    ids, codes, queries, earlier_repos, _ = excluded
    if len(rows) != count: raise ValueError('Unexpected snapshot size')
    for key, blocked in (([p['id'] for p in rows], ids),
                         ([code_key(p['code']) for p in rows], codes),
                         ([query_key(p['query']) for p in rows], queries)):
        if len(set(key)) != count or set(key) & blocked:
            raise ValueError('Independent snapshot overlap or duplicate')
    if any(not p['repository'] or p['repository'] in earlier_repos for p in rows):
        raise ValueError('Independent snapshot repository overlap with train/validation')


def snapshot(root, out, manifest, selection_sha):
    path = out/'snapshot.json'; meta_path = out/'snapshot_manifest.json'
    cfg = manifest['settings']; excluded = exclusions(root)
    expected = dict(dataset=cfg['name'], language=cfg['language'], revision=manifest['revision'],
                    split='test', seed=SAMPLE_SEED, shuffle_buffer=cfg['shuffle_buffer'], size=SAMPLE_SIZE,
                    original_manifest_sha256=file_hash(root/'data/manifest.json'),
                    e15_selection_sha256=selection_sha)
    if path.exists() or meta_path.exists():
        if not (path.exists() and meta_path.exists()):
            raise ValueError('Incomplete independent snapshot; inspect files before rerunning')
        meta = read_json(meta_path)
        if any(meta.get(k)!=v for k,v in expected.items()) or meta.get('snapshot_sha256')!=file_hash(path):
            raise ValueError('Independent snapshot or frozen configuration changed')
        rows = read_json(path); verify_pairs(rows, excluded, SAMPLE_SIZE)
        return rows, meta
    from datasets import load_dataset
    ds = load_dataset(cfg['name'], cfg['language'], split='test', streaming=True, revision=manifest['revision'])
    ds = ds.shuffle(seed=SAMPLE_SEED, buffer_size=cfg['shuffle_buffer'])
    rows, stats = select_pairs(ds, excluded, SAMPLE_SIZE)
    verify_pairs(rows, excluded, SAMPLE_SIZE)
    write_json(path, rows)
    meta = dict(**expected, statistics=stats, snapshot_sha256=file_hash(path),
                exclusions='IDs, whitespace-normalized code, case/space-normalized queries from all previous snapshots; train/validation repositories; E10 query text. Old test repositories may recur; semantic clones not ruled out.')
    write_json(meta_path, meta)
    return rows, meta


def run(root=ROOT, device=None, batch_size=32, base='http://127.0.0.1:11434'):
    root = Path(root); device = torch.device(device) if device else get_device()
    if batch_size < 1: raise ValueError('Invalid batch size')
    f = frozen(root); ev = root/'results/evaluation'; out = ev/'independent'
    selection_path = ev/'query_expansion/selection.json'
    e15 = read_json(selection_path); selection_sha = file_hash(selection_path)
    members = e15['run_ids']; chunk = e15['chunk_method']; method = e15['method']
    if (len(members)!=6 or len(set(members))!=6 or set(members)!=set(f['final'])
        or e15['manifest_sha256']!=f['manifest_sha256']
        or any(e15['checkpoint_sha256'][r]!=f['checkpoint_sha256'][r] for r in members)
        or chunk not in CHUNK_METHODS or method not in METHODS or e15['prompt']!=PROMPT):
        raise ValueError('Frozen E15 configuration mismatch')
    # Snapshot is created and hashed before any E17 scoring; never tune on it.
    pairs, meta = snapshot(root, out, read_json(root/'data/manifest.json'), selection_sha)
    print(f'E17: {len(pairs)} new pairs; frozen {chunk} / {method}', flush=True)
    print('Snapshot:', meta['statistics'], flush=True)
    write_json(out/'selection.json', dict(e15=e15, e15_selection_sha256=selection_sha,
        snapshot_sha256=meta['snapshot_sha256'], protocol='Fixed E15; new disjoint official test subset; no training, tuning, or method selection on E17.'))
    cases = [dict(id=p['id'], query=p['query'], type='original') for p in pairs]
    queries = [p['query'] for p in pairs]; relevant = [[i] for i in range(len(pairs))]
    if method == 'original':
        variants = [[] for _ in pairs]; generation = dict(skipped=True)
    else:
        model = e15['model']; model_digest = e15['model_digest']
        tags = api(base, '/api/tags')['models']
        match = [m for m in tags if model in (m.get('name'), m.get('model'))]
        if not match or match[0]['digest'] != model_digest:
            raise ValueError('Ollama model/digest differs from frozen E15: '+model)
        variants, generation = get_variants(root, cases, base, model, model_digest,
                                            e15['generation_batch'], 'e17_independent')
    start = perf_counter(); baseline = TfidfCodeSearch(pairs).scores(queries)
    baseline_seconds = perf_counter()-start
    prefix, scores, timing = collect(root, pairs, cases, variants, members, chunk, device, batch_size)
    matrices = {'TF-IDF':baseline, 'E13 Ensemble':prefix,
                'E14 Ensemble + Chunking':scores['original'], 'E15 Final Neural System':scores[method]}
    rows = []; predictions = []; by_name = {}
    for name, matrix in matrices.items():
        metrics, ranks, order = ranking(matrix, relevant); by_name[name] = metrics
        rows.append(dict(suite='independent',query_type='original',model=name,**metrics))
        print(f'  {name:29s} MRR={metrics["mrr"]:.4f} R@1={metrics["recall_at_1"]:.4f} '
              f'R@5={metrics["recall_at_5"]:.4f} R@10={metrics["recall_at_10"]:.4f}',flush=True)
        for i,(r, ranked) in enumerate(zip(ranks, order)):
            predictions.append(dict(model=name,id=pairs[i]['id'],query=queries[i],query_type='original',
                alternatives=variants[i] if name=='E15 Final Neural System' else [],
                relevant_ids=[pairs[i]['id']],rank=r,
                top5=[dict(id=pairs[int(j)]['id'],score=float(matrix[i,j])) for j in ranked[:5]]))
    write_csv(out/'metrics.csv', rows); write_json(out/'predictions.json', predictions)
    write_json(out/'timing.json',dict(generation=generation,neural_seconds=timing,device=str(device),
        tfidf_batch_index_and_score_seconds=baseline_seconds,scope='Batched evaluation; not single-query latency'))
    print(f'Independent MRR delta vs TF-IDF: {by_name["E15 Final Neural System"]["mrr"]-by_name["TF-IDF"]["mrr"]:+.4f}',flush=True)
    print('Saved',out,flush=True); return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device',choices=['cpu','cuda','mps']); p.add_argument('--batch-size',type=int,default=32)
    p.add_argument('--ollama-url',default='http://127.0.0.1:11434')
    a = p.parse_args(); run(device=a.device,batch_size=a.batch_size,base=a.ollama_url)


if __name__=='__main__': main()
