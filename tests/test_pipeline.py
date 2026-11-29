import json
import math
import os
import shutil
from pathlib import Path
import numpy as np
import pytest
import torch
import yaml
from semantic_code_search.data import code_key,clean_documentation,digest,file_hash,write_json,read_json
from semantic_code_search.evaluation import ranking
from semantic_code_search.model import create_model
from semantic_code_search.sampling import HardNegativeBatchSampler
from semantic_code_search.augmentation import QueryAugmentationDataset,migrate_legacy
from semantic_code_search.baselines.tfidf import TfidfCodeSearch
from semantic_code_search.experiments import Runner

ROOT=Path(__file__).resolve().parents[1]


def pairs(n,prefix='train'):
    return [dict(id=f'{prefix}-{i}',query=f'find item number {i} in {prefix}',code=f'function item{i}() {{ return {i}; }} // {prefix}',name=f'item{i}',repository=prefix,source_index=i) for i in range(n)]


def test_metrics_and_ties():
    m,r,o=ranking(np.array([[.1,.3,.2],[0,0,0]]),[[2],[1]])
    assert r==[2,2] and m['mrr']==.5 and m['recall_at_1']==0 and m['recall_at_5']==1
    m,r,o=ranking(np.array([[1,2,3]]),[[0,2]])
    assert m['recall_at_1']==.5 and m['mrr']==1
    with pytest.raises(ValueError): ranking([[1,2]],[[]])


@pytest.mark.parametrize('size,batch,pool',[(31,4,7),(33,8,3),(128,16,25),(12,32,4)])
def test_sampler_covers_every_example(size,batch,pool):
    s=HardNegativeBatchSampler(pairs(size),batch,42,pool)
    for epoch in (0,1):
        s.epoch=epoch; batches=list(s)
        assert sorted(i for b in batches for i in b)==list(range(size))
        assert len(batches)==len(s)==math.ceil(size/batch)
        assert all(len(b)==batch for b in batches[:-1]); assert list(s)==batches


def test_augmentation_nested_and_seeded(tmp_path):
    ps=pairs(6); legacy=[dict(index=1,expected_query=ps[1]['query'],paraphrases=['locate a numbered element']),dict(index=2,expected_query='wrong',paraphrases=['x'])]
    path=tmp_path/'legacy.json'; write_json(path,legacy); entries=migrate_legacy(ps,path)
    assert len(entries)==1
    ds=QueryAugmentationDataset(ps,entries,1,42); ds.epoch=3
    assert ds[1]==ds[1] and ds[0]==ps[0] and len(ds)==6
    with pytest.raises(ValueError): QueryAugmentationDataset(ps,entries,2,42)


def test_tfidf_complete_ranking():
    p=[dict(code='function getUserName() {}'),dict(code='function parseDate() {}')]
    s=TfidfCodeSearch(p)
    assert s.retrieve('user name')[0]['code']==p[0]['code']
    assert len(s.retrieve('unseenzz',2))==2


def test_data_cleaning():
    assert code_key('a = 1')==code_key('a=1')
    assert clean_documentation(' hello    world https://example.com @param x')=='hello world'


class FakeTokenizer:
    """Only used for offline orchestration tests, not a BPE implementation."""
    pad_token_id=0; cls_token_id=1; sep_token_id=2
    def __len__(self): return 64
    def __call__(self,texts,max_length=256):
        rows=[[1]+[3+(ord(ch)%61) for ch in t[:max_length-2]]+[2] for t in texts]
        n=max(map(len,rows)); masks=[[1]*len(x)+[0]*(n-len(x)) for x in rows]
        return dict(input_ids=torch.tensor([x+[0]*(n-len(x)) for x in rows]),attention_mask=torch.tensor(masks))


def test_encoder_padding_invariant():
    t=FakeTokenizer(); m=create_model(t,dict(embedding_size=16,number_of_heads=2,number_of_layers=1,feedforward_size=32,dropout=0,query_length=16,code_length=16)).eval()
    x=t(['abc'],16); y=t(['abc','abcdefgh'],16)
    with torch.no_grad():
        a=m(**x)[0]; b=m(**y)[0]
    assert torch.allclose(a,b,atol=1e-6) and torch.allclose(a.norm(),torch.tensor(1.))


def test_training_resume_and_final_evaluation(tmp_path,monkeypatch):
    torch.set_num_threads(1)
    from semantic_code_search import experiments,benchmark
    monkeypatch.setattr(experiments,'load_tokenizer',lambda p:FakeTokenizer()); monkeypatch.setattr(benchmark,'load_tokenizer',lambda p:FakeTokenizer())
    cfg=yaml.safe_load((ROOT/'configs/experiments.yaml').read_text()); cfg['dataset'].update(train_size=12,validation_size=6,test_size=6)
    c=cfg['base']; c.update(train_size=12,epochs=2,batch_size=4,embedding_size=16,number_of_heads=2,number_of_layers=1,feedforward_size=32,query_length=16,code_length=24)
    cfg['protocol'].update(eval_batch_size=4,seeds=[42],confirmation_epochs=2,research_epochs=2,confirmation_candidates=1,scaling_sizes=[6,12],augmentation_sizes=[0,2],final_size=12,
        optimizer_rates={'adamw':[.0001]},batch_sizes=[4],temperatures=[.05],capacities={'medium':dict(embedding_size=16,number_of_heads=2,number_of_layers=1,feedforward_size=32)},dropouts=[.1],schedulers=['constant'])
    files={}
    for split,n in [('train',12),('validation',6),('test',6)]:
        p=tmp_path/'data'/f'{split}.json';write_json(p,pairs(n,split)); files[split]=dict(sha256=file_hash(p),size=n)
    tok=tmp_path/'artifacts/tokenizer.json';write_json(tok,{'mock':True})
    write_json(tmp_path/'data/manifest.json',dict(settings=cfg['dataset'],files=files,tokenizer_sha256=file_hash(tok),statistics={}))
    write_json(tmp_path/'artifacts/paraphrases.json',[dict(id=f'train-{i}',expected_query=pairs(12)[i]['query'],paraphrases=[f'locate numbered element {i}']) for i in range(2)])
    r=Runner(cfg,tmp_path,'cpu'); s=r.run(c); folder=r.runs/s['run_id']; assert r.run(c)==s
    # Simulate interruption after completed checkpoint before summary export.
    (folder/'summary.json').unlink(); (folder/'best.pt').unlink(); s2=r.run(c); assert s2['mrr']==s['mrr']
    for i in range(1,6): r.tune_stage(f'E{i:02d}')
    r.confirm(); r.scaling(); r.augmentation(); r.ablation()
    f=read_json(tmp_path/'results/frozen_selection.json'); assert f['ablation'] and (tmp_path/'checkpoints/best.pt').exists()
    rows=benchmark.final_evaluation(tmp_path,'cpu'); assert rows[0]['model']=='TF-IDF' and all(row['queries']==6 for row in rows)
    from semantic_code_search.reporting import generate
    generate(tmp_path); assert (tmp_path/'results/figures/test_comparison.png').exists() and (tmp_path/'results/figures/loss_curves.svg').exists()


def test_real_bpe_and_parser_when_installed(tmp_path):
    pytest.importorskip('tokenizers'); pytest.importorskip('tree_sitter'); pytest.importorskip('tree_sitter_typescript')
    from semantic_code_search.tokenization import train_tokenizer,load_tokenizer
    from semantic_code_search.parsing.typescript import extract_repository_functions
    p=tmp_path/'tokenizer.json';train_tokenizer(pairs(12),300,p);t=load_tokenizer(p)
    x=t(['find a user','get all users'],max_length=8); assert x['input_ids'].shape[1]<=8
    assert len(extract_repository_functions(ROOT/'tests/fixtures/sample_repository'))>0


def test_numerical_failure_and_legacy_reuse(tmp_path,monkeypatch):
    from semantic_code_search import experiments
    from semantic_code_search.reporting import generate,read_csv
    torch.set_num_threads(1)
    monkeypatch.setattr(experiments,'load_tokenizer',lambda p:FakeTokenizer())
    cfg=yaml.safe_load((ROOT/'configs/experiments.yaml').read_text())
    cfg['dataset'].update(train_size=12,validation_size=6,test_size=6)
    c=cfg['base']; c.update(train_size=12,epochs=2,batch_size=4,embedding_size=16,number_of_heads=2,number_of_layers=1,feedforward_size=32,query_length=16,code_length=24)
    cfg['protocol'].update(eval_batch_size=4,optimizer_rates={'adamw':[.0001,.001]})
    files={}
    for split,n in [('train',12),('validation',6),('test',6)]:
        p=tmp_path/'data'/f'{split}.json'; write_json(p,pairs(n,split)); files[split]=dict(sha256=file_hash(p),size=n)
    tok=tmp_path/'artifacts/tokenizer.json'; write_json(tok,{'mock':True})
    write_json(tmp_path/'data/manifest.json',dict(settings=cfg['dataset'],files=files,tokenizer_sha256=file_hash(tok),statistics={}))
    r=Runner(cfg,tmp_path,'cpu'); result=r.run(c)
    release=read_json(ROOT/'semantic_code_search/run_compatibility.json')
    old_meta=dict(r._run_metadata(c,None),code_sha256=release['original_code_sha256'])
    old_id=digest(old_meta)[:16]; old_folder=r.runs/old_id
    (r.runs/result['run_id']).rename(old_folder)
    write_json(old_folder/'config.json',old_meta)
    old_summary=dict(result,run_id=old_id); old_summary.pop('status'); old_summary.pop('executed_code_sha256')
    write_json(old_folder/'summary.json',old_summary)
    best_hash=file_hash(old_folder/'best.pt')
    real_train=experiments.train_one_epoch; calls=[]
    bad_config=dict(c,learning_rate=.001)
    def interrupt(*args,**kwargs):
        calls.append(args[5]['learning_rate'])
        if len(calls)==2: raise RuntimeError('Synthetic interruption')
        return real_train(*args,**kwargs)
    monkeypatch.setattr(experiments,'train_one_epoch',interrupt)
    with pytest.raises(RuntimeError,match='Synthetic interruption'): r.run(bad_config)
    partial_meta=r._run_metadata(bad_config,None); partial_id=digest(partial_meta)[:16]
    old_partial_meta=dict(partial_meta,code_sha256=release['original_code_sha256'])
    old_partial_id=digest(old_partial_meta)[:16]; old_partial=r.runs/old_partial_id
    (r.runs/partial_id).rename(old_partial); write_json(old_partial/'config.json',old_partial_meta)
    old_last_hash=file_hash(old_partial/'last.pt'); calls.clear()
    def fail_resumed_epoch(*args,**kwargs):
        calls.append(args[5]['learning_rate'])
        raise FloatingPointError('Synthetic non-finite training loss')
    monkeypatch.setattr(experiments,'train_one_epoch',fail_resumed_epoch)
    rows=r.tune_stage('E01'); assert len(rows)==1 and rows[0]['run_id']==old_id
    assert file_hash(old_folder/'best.pt')==best_hash and calls==[.001]
    assert file_hash(old_partial/'last.pt')==old_last_hash
    assert r.state['failed_groups']['E01']==[old_partial_id]
    failed_id=r.state['failed_groups']['E01'][0]; folder=r.runs/failed_id
    failure=read_json(folder/'failure.json'); assert failure['failed_epoch']==2 and failure['epochs_completed']==1
    assert (folder/'last.pt').exists() and not (folder/'best.pt').exists() and not (folder/'summary.json').exists()
    assert r.best(r.rows('E01'))==c
    assert r.tune_stage('E01')==rows and calls==[.001]
    generate(tmp_path)
    exported=read_csv(tmp_path/'results/experiments.csv'); assert {row['status'] for row in exported}=={'completed','failed'}
    bad=next(row for row in exported if row['status']=='failed'); assert bad['mrr']=='' and bad['partial_validation_mrr']!=''
    table=read_csv(tmp_path/'results/validation_summary.csv'); assert any(row['n_failed']=='1' and row['mrr_mean']=='' for row in table)
