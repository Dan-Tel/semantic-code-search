"""Rebuild tables and charts from measured outputs; never synthesize results."""
import csv
from pathlib import Path
import numpy as np
from .data import ROOT, read_json
from .experiments import write_csv

METRICS=('recall_at_1','recall_at_5','recall_at_10','mrr')


def read_csv(p):
    with p.open(newline='',encoding='utf-8') as f: return list(csv.DictReader(f))


def generate(root=ROOT):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    root=Path(root); results=root/'results'; figs=results/'figures'; figs.mkdir(parents=True,exist_ok=True)
    summaries={p.parent.name:read_json(p) for p in sorted((results/'runs').glob('*/summary.json'))}
    failures={p.parent.name:read_json(p) for p in sorted((results/'runs').glob('*/failure.json'))}
    summaries={rid:r for rid,r in summaries.items() if rid not in failures}
    state=read_json(results/'study.json') if (results/'study.json').exists() else {'groups':{}}
    def save(fig,name):
        fig.tight_layout()
        for ext in ('png','svg'): fig.savefig(figs/f'{name}.{ext}',dpi=180)
        plt.close(fig)
    def mean_std(values): return float(np.mean(values)),float(np.std(values,ddof=1)) if len(values)>1 else 0.
    flat=[{**r['config'],**{k:v for k,v in r.items() if k!='config'},'status':r.get('status','completed')} for r in [*summaries.values(),*failures.values()]]
    if flat: write_csv(results/'experiments.csv',flat)
    histories=[]
    for rid in [*summaries,*failures]:
        history=results/'runs'/rid/'history.csv'
        if history.exists():
            for h in read_csv(history): histories.append(dict(run_id=rid,status='failed' if rid in failures else 'completed',**h))
    if histories: write_csv(results/'learning_history.csv',histories)
    group_labels={'E01':lambda c:f"{c['optimizer']} / {c['learning_rate']:g}",'E02':lambda c:f"{c['batch_size']} / {c['temperature']:g}",
                  'E03':lambda c:c['capacity'],'E04':lambda c:f"dropout={c['dropout']:g}",'E05':lambda c:c['scheduler'],
                  'E06':lambda c:str(c['train_size']),'E07':lambda c:str(c['augmentation']),
                  'E08':lambda c:f"QA={bool(c['augmentation'])}, HNS={c['hard_negatives']}",
                  'final_training':lambda c:f"QA={bool(c['augmentation'])}, HNS={c['hard_negatives']}"}
    names={'E01':'optimizer_comparison','E02':'batch_temperature','E03':'model_capacity','E04':'regularization',
           'E05':'scheduler','E06':'data_scaling','E07':'augmentation_scaling','E08':'ablation','final_training':'final_training'}
    group_table=[]
    for g, label_fn in group_labels.items():
        rows=[summaries[r] for r in state['groups'].get(g,[]) if r in summaries]
        failed=[failures[r] for r in state.get('failed_groups',{}).get(g,[]) if r in failures]
        if not rows and not failed: continue
        groups={}; failed_counts={}
        for row in rows: groups.setdefault(label_fn(row['config']),[]).append(row)
        for row in failed:
            label=label_fn(row['config']); groups.setdefault(label,[])
            failed_counts[label]=failed_counts.get(label,0)+1
        labels=list(groups); means=[]; stds=[]
        for label,rs in groups.items():
            agg=dict(group=g,setting=label,n=len(rs),n_failed=failed_counts.get(label,0))
            for metric in (*METRICS,'training_seconds','parameter_count'):
                agg[metric+'_mean'],agg[metric+'_std']=mean_std([r[metric] for r in rs]) if rs else (None,None)
            group_table.append(agg); means.append(agg['mrr_mean']); stds.append(agg['mrr_std'])
        fig,ax=plt.subplots(figsize=(max(6,len(labels)*.75),4))
        for i,(mean,std) in enumerate(zip(means,stds)):
            if mean is not None: ax.bar(i,mean,yerr=std,capsize=3,color='C0')
            if failed_counts.get(labels[i]): ax.text(i,.025 if mean is None else min(.98,mean+.04+(std or 0)),f"{failed_counts[labels[i]]} failed",ha='center',fontsize=8,color='C3')
        ax.set(xticks=range(len(labels)),xticklabels=labels,title=g+' — validation MRR (best checkpoint)',ylabel='MRR',ylim=(0,1)); ax.tick_params(axis='x',rotation=30); save(fig,names[g])
        if not rows: continue
        if g=='E02':
            bs=sorted({r['config']['batch_size'] for r in rows+failed}); ts=sorted({r['config']['temperature'] for r in rows+failed}); grid=np.full((len(bs),len(ts)),np.nan)
            for r in rows: grid[bs.index(r['config']['batch_size']),ts.index(r['config']['temperature'])]=r['mrr']
            fig,ax=plt.subplots(); im=ax.imshow(grid,vmin=0,vmax=1); ax.set(xticks=range(len(ts)),xticklabels=ts,yticks=range(len(bs)),yticklabels=bs,xlabel='Temperature',ylabel='Batch size',title='Validation MRR')
            for i,j in np.ndindex(grid.shape):
                if np.isfinite(grid[i,j]): ax.text(j,i,f'{grid[i,j]:.3f}',ha='center',va='center',color='white' if grid[i,j]<.5 else 'black')
            for r in failed:
                i=bs.index(r['config']['batch_size']); j=ts.index(r['config']['temperature']); ax.text(j,i,'failed',ha='center',va='center',color='C3')
            fig.colorbar(im,ax=ax); save(fig,'batch_temperature_heatmap')
        if g in ('E06','E03'):
            fig,ax=plt.subplots(); ax.scatter([r['training_seconds'] for r in rows],[r['mrr'] for r in rows]);
            for r in rows: ax.annotate(label_fn(r['config']),(r['training_seconds'],r['mrr']),fontsize=7)
            ax.set(xlabel='Training seconds',ylabel='Validation MRR',title=g+' — quality vs cost'); save(fig,names[g]+'_cost')
    if group_table: write_csv(results/'validation_summary.csv',group_table)
    if summaries:
        freeze=read_json(results/'frozen_selection.json') if (results/'frozen_selection.json').exists() else None
        rid=freeze['demo'] if freeze else max(summaries,key=lambda r:summaries[r]['mrr'])
        hist=read_csv(results/'runs'/rid/'history.csv'); x=[int(r['epoch']) for r in hist]
        fig,ax=plt.subplots(); ax.plot(x,[float(r['train_loss']) for r in hist],label='Train'); ax.plot(x,[float(r['validation_loss_native']) for r in hist],label='Validation (native batch/temp)'); ax.set(xlabel='Epoch',ylabel='Contrastive loss',title='Learning curves — '+rid); ax.legend(); save(fig,'loss_curves')
        fig,ax=plt.subplots()
        for m in METRICS: ax.plot(x,[float(r[m]) for r in hist],marker='o',label=m)
        ax.set(xlabel='Epoch',ylabel='Validation score',ylim=(0,1),title='Validation metrics — '+rid); ax.legend(); save(fig,'validation_metrics')
        # Per-run curves are available without adding dozens of files to the root.
        for g in ('E01','E04','E05'):
            rs=[summaries[r] for r in state['groups'].get(g,[]) if r in summaries]
            if not rs: continue
            fig,ax=plt.subplots(figsize=(8,4))
            for r in rs:
                h=read_csv(results/'runs'/r['run_id']/'history.csv'); ax.plot([int(v['epoch']) for v in h],[float(v['mrr']) for v in h],label=group_labels[g](r['config']))
            ax.set(xlabel='Epoch',ylabel='Validation MRR',title=g+' learning dynamics'); ax.legend(fontsize=7); save(fig,names[g]+'_curves')
    all_test=[]; aggregate=[]
    for p in sorted((results/'evaluation').glob('*/metrics.csv')):
        rows=read_csv(p)
        if not rows or not {'query_type','model','train_size','latency_ms_mean'} <= rows[0].keys():
            continue  # E13–E17 have their own schema and no per-query latency.
        all_test.extend(rows); groups={}
        for r in rows:
            # Keep 30k and 100k models separate; baseline is independent of train size.
            key=(r['query_type'],r['model'],r['train_size']); groups.setdefault(key,[]).append(r)
        for (typ,model,size),rs in groups.items():
            agg=dict(suite=p.parent.name,query_type=typ,model=model,train_size=size,n=len(rs))
            for m in (*METRICS,'latency_ms_mean','latency_ms_p95','throughput_qps','index_seconds'):
                agg[m+'_mean'],agg[m+'_std']=mean_std([float(r[m]) for r in rs])
            aggregate.append(agg)
        sub=[r for r in aggregate if r['suite']==p.parent.name and r['query_type']=='all']
        if sub:
            labels=[r['model']+(' / '+r['train_size'] if r['train_size'] else '') for r in sub]; x=np.arange(len(sub)); width=.19
            fig,ax=plt.subplots(figsize=(max(7,len(sub)*1.6),5))
            for j,m in enumerate(METRICS): ax.bar(x+(j-1.5)*width,[r[m+'_mean'] for r in sub],width,yerr=[r[m+'_std'] for r in sub],label=m,capsize=2)
            ax.set(xticks=x,xticklabels=labels,ylabel='Score',ylim=(0,1),title=p.parent.name+' — held-out retrieval'); ax.tick_params(axis='x',rotation=30); ax.legend(); save(fig,p.parent.name+'_comparison')
            fig,ax=plt.subplots(figsize=(8,4)); ax.bar(labels,[r['latency_ms_mean_mean'] for r in sub]); ax.set(ylabel='Milliseconds / query',title=p.parent.name+' — inference latency'); ax.tick_params(axis='x',rotation=30); save(fig,p.parent.name+'_latency')
        if p.parent.name=='robustness':
            rs=[r for r in aggregate if r['suite']=='robustness' and r['query_type']!='all']; types=list(dict.fromkeys(r['query_type'] for r in rs)); models=list(dict.fromkeys(r['model'] for r in rs)); x=np.arange(len(types)); width=.8/len(models)
            fig,ax=plt.subplots(figsize=(8,4))
            for j,m in enumerate(models):
                vals={r['query_type']:r['mrr_mean'] for r in rs if r['model']==m}; ax.bar(x+j*width,[vals.get(t,np.nan) for t in types],width,label=m)
            ax.set(xticks=x+(len(models)-1)*width/2,xticklabels=types,ylabel='MRR',ylim=(0,1),title='Semantic robustness'); ax.tick_params(axis='x',rotation=20); ax.legend(); save(fig,'semantic_robustness')
    write_csv(results/'test_metrics.csv',all_test); write_csv(results/'test_summary.csv',aggregate)
    pred=results/'evaluation/test/predictions.json'
    if pred.exists():
        groups={}
        for row in read_json(pred): groups.setdefault(row['run_id'],[]).append(row['rank'])
        fig,ax=plt.subplots(); edges=[1,2,6,11,51,101,1001,max(1002,max(max(rs) for rs in groups.values())+1)]
        for rid,rs in groups.items():
            if summaries and rid!='tfidf' and rid not in summaries: continue
            if rid!='tfidf' and (results/'frozen_selection.json').exists() and rid!=read_json(results/'frozen_selection.json')['demo']: continue
            ax.stairs(np.histogram(rs,bins=edges)[0]/len(rs),edges,label='TF-IDF' if rid=='tfidf' else 'Selected Transformer')
        ax.set(xscale='log',xlabel='Rank of first relevant function',ylabel='Fraction of queries',title='Test rank distribution'); ax.legend(); save(fig,'rank_distribution')
    manifest=root/'data/manifest.json'
    if manifest.exists():
        from .data import write_json
        stats=read_json(manifest)['statistics']; write_json(results/'dataset_statistics.json',stats)
        if 'train' in stats and 'query_token_lengths' in stats['train']:
            fig,axes=plt.subplots(1,2,figsize=(9,4))
            for ax,field in zip(axes,('query','code')):
                for split,st in stats.items():
                    d=st[field+'_token_lengths']; ax.stairs(np.array(d['counts'])/sum(d['counts']),d['bin_edges'],label=split)
                ax.set(xlabel=field+' tokens (including special tokens)',ylabel='Fraction',xscale='symlog',title=field+' lengths'); ax.legend()
            save(fig,'sequence_lengths')
    # Legacy is deliberately isolated and never aggregated with the new protocol.
    legacy=results/'legacy/history.csv'
    if legacy.exists():
        rows=read_csv(legacy); candidates=[r for r in rows if r.get('train_pairs')=='100000']
        if candidates:
            fig,ax=plt.subplots(); ax.plot([int(r['epoch']) for r in candidates],[float(r['mrr']) for r in candidates],marker='o'); ax.set(xlabel='Epoch',ylabel='Validation MRR',ylim=(0,1),title='Legacy 100k run — preliminary, old protocol'); save(fig,'legacy_100k_mrr')
            fig,ax=plt.subplots(); ax.plot([int(r['epoch']) for r in candidates],[float(r['train_loss']) for r in candidates],marker='o'); ax.set(xlabel='Epoch',ylabel='Training loss',title='Legacy 100k run — preliminary, old protocol'); save(fig,'legacy_100k_loss')
    generate_final_reports(results, save, plt)
    print(f'{len(summaries)} completed training runs; {len(failures)} failed; {len(all_test)} held-out metric rows. Figures: {figs}')


def generate_final_reports(results, save, plt):
    """E13–E17: preserve per-suite schemas, keep exploratory and independent results separate."""
    evaluation=results/'evaluation'
    final_rows=[]
    def load(suite):
        p=evaluation/suite/'metrics.csv'
        return read_csv(p) if p.exists() else []
    def chart(rows, name, title, label):
        if not rows: return
        fig,ax=plt.subplots(figsize=(max(7,len(rows)*.9),4.5))
        vals=[float(r['mrr']) for r in rows]
        bars=ax.bar(range(len(rows)),vals)
        ax.bar_label(bars,fmt='%.4f',padding=2,fontsize=8)
        ax.set(xticks=range(len(rows)),xticklabels=[label(r) for r in rows],ylabel='MRR',ylim=(0,1),title=title)
        ax.tick_params(axis='x',rotation=30); save(fig,name)
    for suite in ('ensemble','chunking','query_expansion'):
        rows=load(suite)
        label=lambda r:r.get('model') or r['method']
        val=[r for r in rows if r['split']=='validation']
        if suite=='ensemble': val=[r for r in val if r['method']!='single']
        chart(val,suite+'_validation',suite+' — validation MRR',label)
        # Keep every measured row, including single models, in the separate CSV.
        final_rows.extend(dict(experiment=suite,**r) for r in rows)
    for suite in ('final_robustness','independent'):
        rows=load(suite)
        final_rows.extend(dict(experiment=suite,**r) for r in rows)
        if suite=='independent':
            chart(rows,'independent_mrr','E17 — new held-out subset MRR',lambda r:r['model'])
        elif rows:
            types=list(dict.fromkeys(r['query_type'] for r in rows if r['query_type']!='all'))
            models=list(dict.fromkeys(r['model'] for r in rows))
            if types and models:
                fig,ax=plt.subplots(figsize=(10,5)); x=np.arange(len(types)); width=.8/len(models)
                for j,m in enumerate(models):
                    lookup={r['query_type']:float(r['mrr']) for r in rows if r['model']==m}
                    ax.bar(x+(j-(len(models)-1)/2)*width,[lookup.get(t,np.nan) for t in types],width,label=m)
                ax.set(xticks=x,xticklabels=types,ylabel='MRR',ylim=(0,1),title='E16 — semantic robustness (LLM-authored stress test)')
                ax.tick_params(axis='x',rotation=15); ax.legend(fontsize=8); save(fig,'final_semantic_robustness')
    if final_rows: write_csv(results/'final_inference_metrics.csv',final_rows)
    # Only selected methods on the original test; no test-set method selection.
    progression=[]
    for suite,names in [('ensemble',('TF-IDF','Neural Ensemble')),('chunking',('prefix_max_50',)),('query_expansion',('mean_25',))]:
        for r in load(suite):
            name=r.get('model') or r.get('method')
            if r['split']=='test' and name in names:
                progression.append(dict(r,display={'prefix_max_50':'E14 + Chunking','mean_25':'E15 + Expansion','Neural Ensemble':'E13 Ensemble'}.get(name,name)))
    chart(progression,'final_test_progression','E13–E15 — previously inspected test (exploratory)',lambda r:r['display'])
