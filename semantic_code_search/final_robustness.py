"""E16: evaluate frozen E15 on the exact E10 queries and full test candidate pool."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .benchmark import frozen
from .baselines.tfidf import TfidfCodeSearch
from .chunking import METHODS as CHUNK_METHODS, prepare_chunks, encode_chunks, pool_scores
from .data import ROOT, file_hash, load_snapshot, read_json, write_json, query_key
from .device import get_device
from .evaluation import encode, ranking, synchronize
from .experiments import write_csv
from .model import create_model
from .tokenization import load_tokenizer
from .query_expansion import PROMPT, METHODS, api, get_variants, aggregate

TYPES = ('original', 'paraphrased', 'conversational', 'low_lexical_overlap')


def build_cases(candidates, labels):
    ids = [p['id'] for p in candidates]
    if len(set(ids)) != len(ids) or not labels or len({r['id'] for r in labels}) != len(labels):
        raise ValueError('Empty labels or duplicate IDs')
    lookup = {p['id']: p for p in candidates}
    cases = []
    for row in labels:
        p = lookup[row['id']]
        if row['original'] != p['query'] or row['code'] != p['code'] or row['reviewed'] is not True:
            raise ValueError('Unreviewed or mismatched robustness case: '+row['id'])
        values = [p['query'], *[row[k] for k in TYPES[1:]]]
        if any(not q.strip() for q in values) or len({query_key(q) for q in values}) != 4:
            raise ValueError('Empty or duplicate query variants: '+row['id'])
        cases.extend(dict(id=p['id'], query=q, type=t) for t,q in zip(TYPES,values))
    return cases


def collect(root, candidates, cases, variants, members, chunk_method, device, batch_size):
    tokpath = root/'artifacts/tokenizer.json'; tok = load_tokenizer(tokpath)
    tokhash = file_hash(tokpath); codes = [p['code'] for p in candidates]
    groups = [[p['query'], *v] for p,v in zip(cases,variants)]
    counts = [len(g) for g in groups]; queries = [q for g in groups for q in g]
    starts = np.r_[0,np.cumsum(counts)[:-1]]
    shape = (len(queries),len(candidates)); total = np.zeros(shape,dtype=np.float64)
    prefix = np.zeros((len(cases),len(candidates)),dtype=np.float64)
    timings = {}; layouts = {}
    for rid in members:
        ck = torch.load(root/'results/runs'/rid/'best.pt',map_location='cpu',weights_only=True)
        if ck['tokenizer_sha256'] != tokhash: raise ValueError('Checkpoint tokenizer mismatch: '+rid)
        cfg = ck['config']; length = cfg['code_length']
        if length not in layouts: layouts[length] = prepare_chunks(tok,codes,length)
        chunks, cc = layouts[length]
        model = create_model(tok,cfg).to(device); model.load_state_dict(ck['model_state_dict'])
        synchronize(device); start = perf_counter()
        cv = encode_chunks(model,tok,chunks,device,batch_size)
        qv = encode(model,tok,queries,cfg['query_length'],device,batch_size)
        for i in range(0,len(queries),128):
            raw = (qv[i:i+128] @ cv.T).numpy()
            if not np.isfinite(raw).all(): raise ValueError('Non-finite scores: '+rid)
            pooled = pool_scores(raw,cc)
            total[i:i+len(raw)] += pooled[chunk_method]/len(members)
            mask = (starts >= i) & (starts < i+len(raw))
            prefix[mask] += pooled['prefix'][starts[mask]-i]/len(members)
        synchronize(device); timings[rid] = perf_counter()-start
        print(f'  {rid}: {len(queries)} query variants, {len(chunks)} code chunks, {timings[rid]:.2f}s',flush=True)
        del model,ck,cv,qv
    return prefix,aggregate(total,counts),timings


def run(root=ROOT,device=None,batch_size=32,base='http://127.0.0.1:11434'):
    root=Path(root); device=torch.device(device) if device else get_device()
    if batch_size<1: raise ValueError('Invalid batch size')
    f=frozen(root); ev=root/'results/evaluation'; out=ev/'final_robustness'
    e13=read_json(ev/'ensemble/selection.json'); e14=read_json(ev/'chunking/selection.json')
    e15=read_json(ev/'query_expansion/selection.json'); members=e15['run_ids']
    method=e15['method']; chunk=e15['chunk_method']
    if len(members)!=6 or len(set(members))!=6 or set(members)!=set(f['final']):
        raise ValueError('Expected frozen six-model ensemble')
    for s in (e13,e14,e15):
        if (set(s['run_ids'])!=set(members) or s['manifest_sha256']!=f['manifest_sha256']
                or any(s['checkpoint_sha256'][r]!=f['checkpoint_sha256'][r] for r in members)):
            raise ValueError('Frozen selection mismatch')
    if (e13['group']!='all6' or e13['method']!='mean_cosine' or e14['method']!=chunk
            or chunk not in CHUNK_METHODS or method not in METHODS or e15['prompt']!=PROMPT):
        raise ValueError('E13/E14/E15 methods or prompt mismatch')
    candidates=load_snapshot(root,'test'); label_path=root/'results/robustness_labels.json'
    cases=build_cases(candidates,read_json(label_path)); queries=[c['query'] for c in cases]
    lookup={p['id']:i for i,p in enumerate(candidates)}; relevant=[[lookup[c['id']]] for c in cases]
    baseline=TfidfCodeSearch(candidates).scores(queries)
    # If E10 output is present, verify the exact ordered case list and baseline ranks.
    prev=ev/'robustness/predictions.json'; checked=False
    if prev.exists():
        old=[p for p in read_json(prev) if p['run_id']=='tfidf']
        _,ranks,_=ranking(baseline,relevant)
        expected=[(c['query'],c['type'],[c['id']],r) for c,r in zip(cases,ranks)]
        observed=[(p['query'],p['query_type'],p['relevant_ids'],p['rank']) for p in old]
        if observed!=expected: raise ValueError('Current cases or baseline ranks differ from E10')
        checked=True
    print(f'E16: {len(cases)} queries, {len(candidates)} candidates; frozen {chunk} / {method}',flush=True)
    print('E10 baseline agreement:', 'verified' if checked else 'not checked (predictions file absent)',flush=True)
    model=e15['model']; model_digest=e15['model_digest']; generation_batch=e15['generation_batch']
    if method=='original':
        variants=[[] for _ in cases]; generation=dict(skipped=True)
    else:
        tags=api(base,'/api/tags')['models']; match=[m for m in tags if model in (m.get('name'),m.get('model'))]
        if not match or match[0]['digest']!=model_digest:
            raise ValueError('Ollama model/digest differs from frozen E15: '+model)
        variants,generation=get_variants(root,cases,base,model,model_digest,generation_batch,'e16_robustness')
    prefix,scores,timing=collect(root,candidates,cases,variants,members,chunk,device,batch_size)
    matrices={'TF-IDF':baseline,'E13 Ensemble':prefix,'E14 Ensemble + Chunking':scores['original'],
              'E15 Final Neural System':scores[method]}
    rows=[]; predictions=[]
    for group in ('all',*TYPES):
        sel=[i for i,c in enumerate(cases) if group=='all' or c['type']==group]
        print('\n'+group,flush=True)
        for name,matrix in matrices.items():
            metrics,ranks,order=ranking(matrix[sel],[relevant[i] for i in sel])
            rows.append(dict(suite='final_robustness',query_type=group,model=name,**metrics))
            print(f'  {name:29s} MRR={metrics["mrr"]:.4f} R@1={metrics["recall_at_1"]:.4f} '
                  f'R@5={metrics["recall_at_5"]:.4f} R@10={metrics["recall_at_10"]:.4f}',flush=True)
            if group=='all':
                for i,r,ranked in zip(sel,ranks,order):
                    predictions.append(dict(model=name,id=cases[i]['id'],query=queries[i],query_type=cases[i]['type'],
                        alternatives=variants[i] if name=='E15 Final Neural System' else [],relevant_ids=[cases[i]['id']],rank=r,
                        top5=[dict(id=candidates[int(j)]['id'],score=float(matrix[i,j])) for j in ranked[:5]]))
    write_csv(out/'metrics.csv',rows); write_json(out/'predictions.json',predictions)
    write_json(out/'selection.json',dict(e15=e15,e10_labels_sha256=file_hash(label_path),e10_baseline_verified=checked,
        protocol='Fixed E15; E10 cases and full frozen test pool; no selection or training; exploratory LLM-authored robustness set'))
    write_json(out/'timing.json',dict(generation=generation,neural_seconds=timing,device=str(device),
        scope='Batched evaluation and uncached generation; not single-query latency'))
    print('Saved',out,flush=True); return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device',choices=['cpu','cuda','mps']); p.add_argument('--batch-size',type=int,default=32)
    p.add_argument('--ollama-url',default='http://127.0.0.1:11434')
    a=p.parse_args(); run(device=a.device,batch_size=a.batch_size,base=a.ollama_url)


if __name__=='__main__': main()
