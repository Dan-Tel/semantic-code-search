"""Config-driven training, resume, tuning and research stages."""
import csv
import math
import platform
import random
import shutil
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from torch.utils.data import DataLoader
from .data import ROOT, digest, file_hash, load_snapshot, read_json, write_json
from .device import get_device
from .model import create_model
from .tokenization import load_tokenizer
from .training import train_one_epoch
from .evaluation import evaluate_retrieval, synchronize
from .augmentation import QueryAugmentationDataset
from .sampling import HardNegativeBatchSampler


def write_csv(path, rows):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    if not rows: return
    fields=list(dict.fromkeys(k for row in rows for k in row))
    tmp=path.with_suffix('.tmp')
    with tmp.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
    tmp.replace(path)


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True,warn_only=True)
    if torch.backends.cudnn.is_available(): torch.backends.cudnn.benchmark=False


def optimizer_for(model,c):
    kw=dict(lr=c['learning_rate'],weight_decay=c['weight_decay'])
    if c['optimizer']=='adamw': return torch.optim.AdamW(model.parameters(),**kw)
    if c['optimizer']=='adam': return torch.optim.Adam(model.parameters(),**kw)
    if c['optimizer']=='sgd': return torch.optim.SGD(model.parameters(),momentum=.9,**kw)
    raise ValueError('Unknown optimizer')


def scheduler_for(opt,c,steps):
    if c['scheduler']=='constant': return None
    if c['scheduler']!='warmup_cosine': raise ValueError('Unknown scheduler')
    warm=max(1,int(steps*c['warmup_fraction']))
    def scale(s):
        if s<warm: return (s+1)/warm
        return .5*(1+math.cos(math.pi*min(1,(s-warm)/max(1,steps-warm))))
    return torch.optim.lr_scheduler.LambdaLR(opt,scale)


def atomic_torch(path,obj):
    tmp=path.with_suffix('.tmp'); torch.save(obj,tmp); tmp.replace(path)


class Runner:
    def __init__(self, settings, root=ROOT, device=None):
        self.root=Path(root); self.settings=settings; self.p=settings['protocol']; self.base=settings['base']
        self.device=torch.device(device) if device else get_device()
        self.manifest=read_json(self.root/'data/manifest.json')
        if self.manifest['settings']!=settings['dataset']: raise ValueError('Run prepare with the same config first')
        self.train=load_snapshot(self.root,'train'); self.val=load_snapshot(self.root,'validation')
        self.tokenizer_path=self.root/'artifacts/tokenizer.json'
        if file_hash(self.tokenizer_path)!=self.manifest['tokenizer_sha256']: raise ValueError('Tokenizer hash mismatch')
        self.tokenizer=load_tokenizer(self.tokenizer_path)
        self.runs=self.root/'results/runs'; self.runs.mkdir(parents=True,exist_ok=True)
        self.state_path=self.root/'results/study.json'
        self.identity=digest([settings,self.manifest])
        self.state=read_json(self.state_path) if self.state_path.exists() else {'identity':self.identity,'groups':{}}
        if self.state['identity']!=self.identity: raise ValueError('Study config changed. Archive results/study.json before starting new study.')

    def save(self): write_json(self.state_path,self.state)

    def _run_metadata(self,c,aug_hash):
        # The exact original and patched source trees are declared in a release manifest.
        # Only this reviewed, non-training-changing migration can reuse old IDs.
        code_hash=digest({p.name:file_hash(p) for p in sorted(Path(__file__).parent.glob('*.py'))})
        meta={'config':c,'data_sha256':self.manifest['files']['train']['sha256'],
              'validation_sha256':self.manifest['files']['validation']['sha256'], 'tokenizer_sha256':self.manifest['tokenizer_sha256'],
              'augmentation_sha256':aug_hash,'protocol':{k:self.p[k] for k in ('eval_batch_size','eval_temperature')},
              'code_sha256':code_hash,'device':str(self.device),'torch_version':str(torch.__version__),
              'hardware':torch.cuda.get_device_name(self.device) if self.device.type=='cuda' else platform.machine(),
              'python_version':platform.python_version()}
        return meta

    def _resolve_run(self,meta):
        rid=digest(meta)[:16]
        if (self.runs/rid).exists(): return rid,meta
        compatibility=Path(__file__).with_name('run_compatibility.json')
        if compatibility.exists():
            release=read_json(compatibility)
            if meta['code_sha256']==release['patched_code_sha256']:
                old=dict(meta,code_sha256=release['original_code_sha256'])
                old_id=digest(old)[:16]; config=self.runs/old_id/'config.json'
                if config.exists() and read_json(config)==old:
                    print('Compatible original run',old_id,flush=True)
                    return old_id,old
        return rid,meta

    def run(self,c):
        if not 2<=c['train_size']<=len(self.train) or c['batch_size']<2 or c['epochs']<1 or c['temperature']<=0 or c['learning_rate']<=0:
            raise ValueError('Invalid training config')
        pairs=self.train[:c['train_size']]; aug_path=self.root/'artifacts/paraphrases.json'
        entries=read_json(aug_path) if c['augmentation'] else []
        aug_hash=digest(entries) if entries else None
        current_meta=self._run_metadata(c,aug_hash)
        rid,meta=self._resolve_run(current_meta); folder=self.runs/rid; folder.mkdir(exist_ok=True)
        best_path=folder/'best.pt'; last_path=folder/'last.pt'; summary_path=folder/'summary.json'
        failure_path=folder/'failure.json'
        if failure_path.exists():
            print('Skip failed',rid,flush=True); return read_json(failure_path)
        if summary_path.exists() and best_path.exists():
            print('Reuse',rid,flush=True); return read_json(summary_path)
        if (folder/'config.json').exists() and read_json(folder/'config.json')!=meta:
            raise ValueError(f'Run metadata mismatch: {rid}')
        write_json(folder/'config.json',meta)
        set_seed(c['seed']); model=create_model(self.tokenizer,c).to(self.device); opt=optimizer_for(model,c)
        scheduler=scheduler_for(opt,c,math.ceil(len(pairs)/c['batch_size'])*c['epochs'])
        ds=QueryAugmentationDataset(pairs,entries,c['augmentation'],c['seed']) if c['augmentation'] else pairs
        sampler=HardNegativeBatchSampler(pairs,c['batch_size'],c['seed']) if c['hard_negatives'] else None
        history=[]; best=None; best_weights=None; start_epoch=1
        if last_path.exists():
            last=torch.load(last_path,map_location='cpu',weights_only=True)
            model.load_state_dict(last['model_state_dict']); opt.load_state_dict(last['optimizer_state_dict'])
            if scheduler is not None: scheduler.load_state_dict(last['scheduler'])
            history=last['history']; best=last['best']; best_weights=last['best_weights']; start_epoch=len(history)+1
            print('Resume',rid,'epoch',start_epoch,flush=True)
        for epoch in range(start_epoch,c['epochs']+1):
            if c['patience'] and best and epoch-1-best['epoch']>=c['patience']: break
            set_seed(c['seed']+epoch)
            if c['augmentation']: ds.epoch=epoch
            if sampler:
                sampler.epoch=epoch; loader=DataLoader(ds,batch_sampler=sampler,num_workers=0)
            else: loader=DataLoader(ds,batch_size=c['batch_size'],shuffle=True,generator=torch.Generator().manual_seed(c['seed']+epoch),num_workers=0)
            if self.device.type=='cuda': torch.cuda.reset_peak_memory_stats(self.device)
            synchronize(self.device); t=perf_counter(); lr=opt.param_groups[0]['lr']
            try:
                loss,steps=train_one_epoch(model,loader,self.tokenizer,opt,self.device,c,scheduler)
                synchronize(self.device); seconds=perf_counter()-t
                metrics=evaluate_retrieval(model,self.val,self.tokenizer,self.device,c,self.p)
                if not math.isfinite(loss) or any(not math.isfinite(metrics[k]) for k in
                    ('mrr','recall_at_1','recall_at_5','recall_at_10','validation_loss','validation_loss_native')):
                    raise FloatingPointError('Non-finite training or validation metric')
            except FloatingPointError as exc:
                # The failed epoch is not a valid checkpoint. Keep previous epochs and last.pt.
                write_csv(folder/'history.csv',history)
                failure=dict(run_id=rid,config=c,status='failed',error_type=type(exc).__name__,
                    error=str(exc),failed_epoch=epoch,epochs_completed=len(history),
                    partial_validation_mrr=best['mrr'] if best else None,
                    executed_code_sha256=current_meta['code_sha256'])
                write_json(failure_path,failure)
                print(f'Failed {rid} epoch {epoch}: {exc}; continuing sweep',flush=True)
                return failure
            row=dict(epoch=epoch,train_loss=loss,**metrics,train_seconds=seconds,
                     learning_rate=lr,optimizer_steps=steps+(history[-1]['optimizer_steps'] if history else 0),
                     peak_gpu_memory_bytes=torch.cuda.max_memory_allocated(self.device) if self.device.type=='cuda' else None)
            history.append(row)
            if best is None or row['mrr']>best['mrr']:
                best=row; best_weights={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            atomic_torch(last_path,dict(model_state_dict=model.state_dict(),optimizer_state_dict=opt.state_dict(),
                         scheduler=scheduler.state_dict() if scheduler else None,history=history,best=best,best_weights=best_weights))
            write_csv(folder/'history.csv',history)
            print(f'{rid} epoch {epoch}/{c["epochs"]} loss={loss:.4f} val MRR={row["mrr"]:.4f}',flush=True)
        if not best: raise ValueError('No completed epoch')
        atomic_torch(best_path,dict(model_state_dict=best_weights,epoch=best['epoch'],config=c,metrics=best,
                                    tokenizer_sha256=meta['tokenizer_sha256'],run_id=rid))
        write_csv(folder/'history.csv',history)
        summary=dict(run_id=rid,config=c,status='completed',executed_code_sha256=current_meta['code_sha256'],best_epoch=best['epoch'],**{k:best[k] for k in ('mrr','recall_at_1','recall_at_5','recall_at_10','validation_loss')},
                     training_seconds=sum(r['train_seconds'] for r in history),epochs_completed=len(history),
                     parameter_count=sum(p.numel() for p in model.parameters()),checkpoint_bytes=best_path.stat().st_size,
                     peak_gpu_memory_bytes=max((r['peak_gpu_memory_bytes'] or 0 for r in history)) if self.device.type=='cuda' else None,
                     hardware=torch.cuda.get_device_name(self.device) if self.device.type=='cuda' else platform.machine(),device=str(self.device))
        write_json(summary_path,summary); return summary

    def group(self,name,configs):
        # Deduplicate identical runs while preserving their order and group membership.
        configs=list({digest(c):c for c in configs}.values()); rows=[]; failures=[]
        for c in configs:
            result=self.run(c)
            (failures if result.get('status')=='failed' else rows).append(result)
        self.state['groups'][name]=[r['run_id'] for r in rows]
        self.state.setdefault('failed_groups',{})[name]=[r['run_id'] for r in failures]
        self.save()
        print(f'{name}: {len(rows)} completed, {len(failures)} failed',flush=True)
        if not rows: raise ValueError(f'All configurations failed in {name}; see results/runs/*/failure.json')
        return rows

    def rows(self,group):
        if group not in self.state['groups']: raise ValueError(f'Run prerequisite {group} first')
        return [read_json(self.runs/r/'summary.json') for r in self.state['groups'][group]]

    @staticmethod
    def best(rows):
        if not rows: raise ValueError('No successful configurations available for selection')
        return max(rows,key=lambda r:r['mrr'])['config'].copy()

    @staticmethod
    def averaged(rows, required_seeds=None):
        groups={}
        for r in rows:
            c={k:v for k,v in r['config'].items() if k!='seed'}; groups.setdefault(digest(c),[]).append(r)
        eligible=[rs for rs in groups.values() if required_seeds is None or {r['config']['seed'] for r in rs}==set(required_seeds)]
        if not eligible: raise ValueError('No configuration completed all required seeds')
        return sorted(eligible,key=lambda rs:-np.mean([r['mrr'] for r in rs]))

    def tune_stage(self,stage):
        p=self.p; c=self.base.copy() if stage=='E01' else self.best(self.rows(f'E{int(stage[1:])-1:02d}'))
        if stage=='E01': configs=[dict(c,optimizer=o,learning_rate=lr) for o,lrs in p['optimizer_rates'].items() for lr in lrs]
        elif stage=='E02': configs=[dict(c,batch_size=b,temperature=t) for b in p['batch_sizes'] for t in p['temperatures']]
        elif stage=='E03': configs=[dict(c,capacity=name,**values) for name,values in p['capacities'].items()]
        elif stage=='E04': configs=[dict(c,dropout=d) for d in p['dropouts']]
        elif stage=='E05': configs=[dict(c,scheduler=s) for s in p['schedulers']]
        else: raise ValueError(stage)
        return self.group(stage,configs)

    def confirm(self):
        # Top candidates from final scheduler comparison, same fixed 10-epoch budget across seeds.
        top=sorted(self.rows('E05'),key=lambda r:-r['mrr'])[:self.p['confirmation_candidates']]
        rows=self.group('confirmation',[dict(r['config'],epochs=self.p['confirmation_epochs'],seed=s,patience=0) for r in top for s in self.p['seeds']])
        self.state['base_selected']=self.averaged(rows,self.p['seeds'])[0][0]['config']; self.save()

    def scaling(self):
        c=self.state['base_selected']; p=self.p
        self.group('E06',[dict(c,train_size=n,epochs=p['research_epochs'],seed=s,patience=0) for n in p['scaling_sizes'] for s in p['seeds']])

    def augmentation(self):
        c=self.state['base_selected']; p=self.p
        self.group('E07',[dict(c,augmentation=n,epochs=p['research_epochs'],seed=p['seeds'][0],patience=0) for n in p['augmentation_sizes']])

    def ablation(self):
        c=self.state['base_selected']; p=self.p
        positive=[r for r in self.rows('E07') if r['config']['augmentation']>0]
        if not positive: raise ValueError('E07 needs positive augmentation settings')
        n=self.best(positive)['augmentation']
        rows=self.group('E08',[dict(c,augmentation=a,hard_negatives=h,seed=s,epochs=p['research_epochs'],patience=0) for a in (0,n) for h in (False,True) for s in p['seeds']])
        ranked=self.averaged(rows,p['seeds']); vanilla=next((rs for rs in ranked if not rs[0]['config']['augmentation'] and not rs[0]['config']['hard_negatives']),None)
        if vanilla is None: raise ValueError('Vanilla model did not complete all required seeds')
        improved=ranked[0]; configs=[dict(vanilla[0]['config'],train_size=p['final_size'],seed=s,patience=p['final_patience']) for s in p['seeds']]
        if improved!=vanilla: configs += [dict(improved[0]['config'],train_size=p['final_size'],seed=s,patience=p['final_patience']) for s in p['seeds']]
        final=self.group('final_training',configs)
        if len(final)!=len(configs): raise ValueError('Final training has failed seeds; do not freeze an incomplete comparison')
        # Freeze all ablations (30k) and final-size models. Demo uses best final validation run, never test.
        demo=max(final,key=lambda r:r['mrr'])
        freeze=dict(identity=self.identity,ablation=[r['run_id'] for r in rows],final=[r['run_id'] for r in final],demo=demo['run_id'],
                    selected_augmentation=n,improvement_selected=improved!=vanilla,
                    manifest_sha256=file_hash(self.root/'data/manifest.json'),
                    checkpoint_sha256={rid:file_hash(self.runs/rid/'best.pt') for rid in dict.fromkeys([r['run_id'] for r in rows+final])})
        path=self.root/'results/frozen_selection.json'
        if path.exists() and read_json(path)!=freeze: raise ValueError('Selection already frozen. Start a new study rather than tuning on test.')
        write_json(path,freeze)
        cp=self.root/'checkpoints'; cp.mkdir(exist_ok=True)
        shutil.copy2(self.runs/demo['run_id']/'best.pt',cp/'best.pt')
        shutil.copy2(self.tokenizer_path,cp/'tokenizer.json')
        print('Frozen selection; demo checkpoint:',demo['run_id'],flush=True)
