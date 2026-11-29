"""Single entry point. Run `python -m semantic_code_search --help`."""
import argparse
import os
from pathlib import Path
from .data import ROOT, read_json, write_json, load_snapshot


def main(argv=None):
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    import yaml
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=ROOT/'configs/experiments.yaml'); parser.add_argument('--device',choices=['cpu','cuda','mps'])
    sub=parser.add_subparsers(dest='command',required=True)
    for name in ('prepare','tune','confirm','scaling','ablation','evaluate','report','reproduce','robustness','repository-eval'):
        sub.add_parser(name)
    ex=sub.add_parser('experiment'); ex.add_argument('id',choices=[f'E{i:02d}' for i in range(1,13)])
    aug=sub.add_parser('augment'); aug.add_argument('--target',type=int,default=10000); aug.add_argument('--model',default='qwen3:8b'); aug.add_argument('--generate-missing',action='store_true')
    rt=sub.add_parser('robustness-template'); rt.add_argument('--count',type=int)
    rp=sub.add_parser('repository-template'); rp.add_argument('repository')
    d=sub.add_parser('demo'); d.add_argument('--repository',default=str(ROOT/'tests/fixtures/sample_repository')); d.add_argument('--query',default='find a user by id'); d.add_argument('--top-k',type=int,default=5)
    a=parser.parse_args(argv); cfg=yaml.safe_load(a.config.read_text()); cmd=a.command
    if cmd=='prepare':
        from .data import prepare
        prepare(cfg['dataset']); return
    if cmd=='augment':
        if (ROOT/'results/frozen_selection.json').exists(): raise SystemExit('Study is frozen; do not change augmentation.')
        from .augmentation import migrate_legacy
        import random
        pairs=load_snapshot(ROOT,'train')[:cfg['base']['train_size']]; path=ROOT/'artifacts/paraphrases.json'
        if not 1<=a.target<=len(pairs): raise ValueError('Invalid augmentation target')
        entries=read_json(path) if path.exists() else migrate_legacy(pairs,ROOT/'artifacts/legacy_paraphrases.json')
        # Never accept paraphrases copied from a held-out query. Keep stable order for nested coverage.
        from .data import query_key
        held={query_key(p['query']) for p in load_snapshot(ROOT,'validation')+load_snapshot(ROOT,'test')}
        valid={p['id']:p['query'] for p in pairs}; seen=set(); filtered=[]
        for e in entries:
            if e['id'] in seen or valid.get(e['id'])!=e['expected_query']: continue
            variants=[v for v in e['paraphrases'] if isinstance(v,str) and v.strip() and query_key(v) not in held]
            if variants:
                filtered.append(dict(e,paraphrases=variants)); seen.add(e['id'])
        entries=filtered; write_json(path,entries)
        if len(entries)<a.target and a.generate_missing:
            from scripts.generate_paraphrases import generate
            order=list(pairs); random.Random(42).shuffle(order)
            for p in order:
                if p['id'] in seen: continue
                variants=[v for v in generate(a.model,p['query'],p['code']) if query_key(v) not in held]
                if not variants: continue
                entries.append(dict(id=p['id'],expected_query=p['query'],paraphrases=variants)); seen.add(p['id']); write_json(path,entries)
                if len(entries)>=a.target: break
        print(f'{len(entries)} verified-by-ID training pairs with paraphrases (semantic quality not manually verified).')
        if len(entries)<a.target: raise SystemExit('Insufficient matched legacy paraphrases. Start Ollama and rerun augment --generate-missing.')
        return
    if cmd=='report':
        from .reporting import generate
        generate(); return
    if cmd=='demo':
        from scripts.search_for_vscode import run_search
        from argparse import Namespace
        import json
        print(json.dumps(run_search(Namespace(query=a.query,top_k=a.top_k,ask=False,no_rewrite=True),Path(a.repository).resolve()),indent=2)); return
    from .benchmark import final_evaluation, robustness_template, robustness, repository_template, repository_benchmark
    if cmd=='evaluate': final_evaluation(device=a.device); return
    if cmd=='robustness-template': robustness_template(count=a.count or cfg['protocol']['robustness_count']); return
    if cmd=='robustness': robustness(device=a.device); return
    if cmd=='repository-template': repository_template(a.repository); return
    if cmd=='repository-eval': repository_benchmark(device=a.device); return
    if cmd=='reproduce' and (ROOT/'results/frozen_selection.json').exists():
        final_evaluation(device=a.device)
        from .reporting import generate
        generate(); return
    if cmd=='reproduce':
        from .data import prepare
        prepare(cfg['dataset'])
        # Reuse only validated legacy entries; fail with guidance if regeneration is required.
        main(['--config',str(a.config),'augment','--target',str(max(cfg['protocol']['augmentation_sizes']))])
    if cmd=='experiment' and int(a.id[1:])>=9:
        if a.id=='E09': final_evaluation(device=a.device)
        elif a.id=='E10': robustness(device=a.device)
        elif a.id=='E11': repository_benchmark(device=a.device)
        else:
            from .reporting import generate
            generate(); print('See results/evaluation/*/error_analysis.json; annotate categories manually.')
        return
    from .experiments import Runner
    if (ROOT/'results/frozen_selection.json').exists():
        raise SystemExit('Study is frozen. Use evaluate/report/demo or archive the study to start a new one.')
    r=Runner(cfg,device=a.device)
    if cmd=='experiment':
        i=int(a.id[1:])
        if i<=5: r.tune_stage(a.id)
        elif i==6: r.scaling()
        elif i==7: r.augmentation()
        elif i==8: r.ablation()
        return
    if cmd in ('tune','reproduce'):
        for i in range(1,6): r.tune_stage(f'E{i:02d}')
        r.confirm()
    if cmd=='confirm': r.confirm()
    if cmd in ('scaling','reproduce'): r.scaling()
    if cmd in ('ablation','reproduce'): r.augmentation(); r.ablation()
    if cmd=='reproduce':
        final_evaluation(device=a.device)
        from .reporting import generate
        generate(); print('For E10/E11, create and review independent labels using the template commands.')
