"""Held-out evaluation and independently labelled robustness/repository benchmarks."""
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from .data import ROOT, read_json, write_json, load_snapshot, file_hash, code_key, query_key
from .evaluation import encode, ranking, synchronize
from .baselines.tfidf import TfidfCodeSearch
from .model import create_model
from .tokenization import load_tokenizer
from .device import get_device
from .experiments import write_csv


def model_label(c):
    return ('Transformer + QA + HNS' if c['augmentation'] and c['hard_negatives'] else
            'Transformer + QA' if c['augmentation'] else 'Transformer + HNS' if c['hard_negatives'] else 'Vanilla Transformer')


def evaluate_suite(root, candidates, cases, run_ids, suite, device=None):
    root=Path(root); device=torch.device(device) if device else get_device(); out=root/'results/evaluation'/suite
    ids=[p['id'] for p in candidates]
    if len(ids)!=len(set(ids)): raise ValueError('Duplicate candidate IDs')
    lookup={x:i for i,x in enumerate(ids)}; queries=[c['query'] for c in cases]
    relevant=[[lookup[i] for i in c['relevant_ids']] for c in cases]
    codes=[p['code'] for p in candidates]; rows=[]; errors=[]
    groups=list(dict.fromkeys(c.get('type','all') for c in cases))
    if len(groups)>1: groups=['all']+groups
    tok=load_tokenizer(root/'artifacts/tokenizer.json') if run_ids else None
    for rid in [None,*run_ids]:
        start=perf_counter(); config={}; model=None
        if rid is None:
            baseline=TfidfCodeSearch(candidates); name='TF-IDF'; index_seconds=perf_counter()-start
            scores=baseline.scores(queries)
            search_one=lambda q:baseline.scores([q])[0]
            params=None
        else:
            ck=torch.load(root/'results/runs'/rid/'best.pt',map_location='cpu',weights_only=True); config=ck['config']
            if ck['tokenizer_sha256']!=file_hash(root/'artifacts/tokenizer.json'): raise ValueError('Tokenizer mismatch')
            model=create_model(tok,config).to(device); model.load_state_dict(ck['model_state_dict']); name=model_label(config)
            synchronize(device); start=perf_counter(); vectors=encode(model,tok,codes,config['code_length'],device,32); synchronize(device)
            index_seconds=perf_counter()-start
            qv=encode(model,tok,queries,config['query_length'],device,32); scores=(qv@vectors.T).numpy()
            search_one=lambda q:(encode(model,tok,[q],config['query_length'],device,1)@vectors.T).numpy()[0]
            params=sum(p.numel() for p in model.parameters())
        # Warm-up and identical single-query protocol, including ranking; excludes index construction.
        search_one(queries[0]); times=[]
        for q in queries[:min(100,len(queries))]:
            synchronize(device); t=perf_counter(); np.argsort(-search_one(q),kind='stable'); synchronize(device); times.append(perf_counter()-t)
        for g in groups:
            sel=[i for i,c in enumerate(cases) if g=='all' or c.get('type','all')==g]
            metrics,ranks,order=ranking(scores[sel],[relevant[i] for i in sel])
            rows.append(dict(suite=suite,query_type=g,model=name,run_id=rid or 'tfidf',train_size=config.get('train_size'),seed=config.get('seed'),
                             **metrics,index_seconds=index_seconds,latency_ms_mean=1000*np.mean(times),latency_ms_p95=1000*np.percentile(times,95),
                             throughput_qps=len(times)/sum(times),parameter_count=params,latency_scope='first_100_queries_all_types',device=str(device) if rid else 'cpu'))
            if g=='all':
                for i,r,ranked in zip(sel,ranks,order):
                    errors.append(dict(run_id=rid or 'tfidf',model=name,query=queries[i],query_type=cases[i].get('type','all'),rank=r,
                                       relevant_ids=[ids[j] for j in relevant[i]],top5=[{'id':ids[int(j)],'score':float(scores[i,j])} for j in ranked[:5]]))
    write_csv(out/'metrics.csv',rows); write_json(out/'predictions.json',errors)
    # Balanced, inspectable sample; human classifications remain explicitly unlabelled.
    examples=[]
    for rid in dict.fromkeys(e['run_id'] for e in errors):
        subset=[e for e in errors if e['run_id']==rid]
        for e in [x for x in subset if x['rank']==1][:5]+[x for x in subset if x['rank']>1][:10]:
            examples.append(dict(**{k:v for k,v in e.items() if k!='top5'},
                                 relevant=[candidates[lookup[i]] for i in e['relevant_ids']],
                                 top5=[{**candidates[lookup[t['id']]],'score':t['score']} for t in e['top5']],
                                 error_category=None,analysis=None))
    analysis_path=out/'error_analysis.json'
    if not analysis_path.exists(): write_json(analysis_path,examples)
    print('Saved',out,flush=True); return rows


def frozen(root):
    root=Path(root); f=read_json(root/'results/frozen_selection.json'); state=read_json(root/'results/study.json')
    if f['identity']!=state['identity']: raise ValueError('Selection identity mismatch')
    manifest=read_json(root/'data/manifest.json')
    if f['manifest_sha256']!=file_hash(root/'data/manifest.json'): raise ValueError('Frozen dataset manifest changed')
    if manifest['tokenizer_sha256']!=file_hash(root/'artifacts/tokenizer.json'): raise ValueError('Frozen tokenizer changed')
    for rid,sha in f['checkpoint_sha256'].items():
        if file_hash(root/'results/runs'/rid/'best.pt')!=sha: raise ValueError('Frozen checkpoint changed: '+rid)
    return f


def final_evaluation(root=ROOT,device=None):
    root=Path(root); f=frozen(root); test=load_snapshot(root,'test')
    cases=[dict(query=p['query'],relevant_ids=[p['id']]) for p in test]
    return evaluate_suite(root,test,cases,list(dict.fromkeys(f['ablation']+f['final'])),'test',device)


def robustness_template(root=ROOT,count=100):
    root=Path(root); frozen(root); test=load_snapshot(root,'test')
    if count>len(test): raise ValueError('Too few test pairs')
    import random
    sample=random.Random(42).sample(test,count)
    path=root/'results/robustness_labels.json'
    if path.exists(): raise FileExistsError(path)
    write_json(path,[dict(id=p['id'],original=p['query'],code=p['code'],paraphrased='',conversational='',low_lexical_overlap='',reviewed=False) for p in sample])
    print('Fill all three variants and mark reviewed=true:',path)


def robustness(root=ROOT,device=None):
    root=Path(root); f=frozen(root); test=load_snapshot(root,'test'); by_id={p['id']:p for p in test}
    labels=read_json(root/'results/robustness_labels.json'); cases=[]
    if not labels: raise ValueError('Empty robustness labels')
    if len({r['id'] for r in labels})!=len(labels): raise ValueError('Duplicate robustness ID')
    for row in labels:
        p=by_id[row['id']]
        if row['original']!=p['query'] or row['code']!=p['code'] or not row['reviewed']: raise ValueError('Unreviewed or mismatched robustness case')
        values=[p['query']]+[row[k] for k in ('paraphrased','conversational','low_lexical_overlap')]
        if any(not x.strip() for x in values) or len({query_key(x) for x in values})!=4: raise ValueError('Empty or duplicate query variants')
        for typ,q in zip(('original','paraphrased','conversational','low_lexical_overlap'),values): cases.append(dict(type=typ,query=q,relevant_ids=[p['id']]))
    return evaluate_suite(root,test,cases,f['final'],'robustness',device)


def repository_template(repository,root=ROOT):
    from .parsing.typescript import extract_repository_functions
    root=Path(root); frozen(root); repo=Path(repository).resolve(); candidates=extract_repository_functions(repo)
    if not candidates: raise ValueError('No supported functions found')
    for p in candidates:
        from .data import digest
        p['path']=str(Path(p['path']).relative_to(repo)); p['id']=digest([p['path'],p['start_line'],p['code']])
    path=root/'results/repository_labels.json'
    if path.exists(): raise FileExistsError(path)
    write_json(path,dict(repository=str(repo),repository_not_in_training=False,candidates=candidates,cases=[dict(query='',relevant_ids=[])]))
    print('Fill 30–50 reviewed queries and relevance IDs; verify repository not in training:',path)


def repository_benchmark(root=ROOT,device=None):
    root=Path(root); f=frozen(root); data=read_json(root/'results/repository_labels.json')
    if not data['repository_not_in_training']: raise ValueError('Verify held-out repository before evaluation')
    train=load_snapshot(root,'train'); seen={code_key(p['code']) for p in train}
    if any(code_key(p['code']) in seen for p in data['candidates']): raise ValueError('Repository candidate overlaps training code')
    cases=data['cases']
    if not 30<=len(cases)<=50 or any(not c['query'].strip() or not c['relevant_ids'] for c in cases): raise ValueError('Provide 30–50 labelled queries')
    return evaluate_suite(root,data['candidates'],cases,f['final'],'repository',device)
