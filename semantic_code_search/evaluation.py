"""One ranking protocol for neural and lexical models, including deterministic ties."""
from time import perf_counter
import numpy as np
import torch
import torch.nn.functional as F
from .tokenization import tokenize_batch


def synchronize(device):
    if device.type == 'cuda': torch.cuda.synchronize(device)
    elif device.type == 'mps': torch.mps.synchronize()


@torch.inference_mode()
def encode(model, tokenizer, texts, length, device, batch_size):
    model.eval()
    if not texts: raise ValueError('Empty text collection')
    out = []
    for i in range(0,len(texts),batch_size):
        x = tokenize_batch(tokenizer,texts[i:i+batch_size],length,device)
        out.append(model(x['input_ids'],x['attention_mask']).float().cpu())
    return torch.cat(out)


def ranking(scores, relevant):
    scores = np.asarray(scores)
    if scores.ndim != 2 or len(scores) != len(relevant) or not np.isfinite(scores).all():
        raise ValueError('Invalid ranking inputs')
    # Stable ties resolved by candidate order, fixed by dataset snapshot.
    order = np.argsort(-scores, axis=1, kind='stable')
    ranks = []; recalls = {k: [] for k in (1,5,10)}
    for row, ids in zip(order,relevant):
        ids = set(ids)
        if not ids or min(ids)<0 or max(ids)>=scores.shape[1]: raise ValueError('Invalid relevance labels')
        hits = np.flatnonzero(np.isin(row,list(ids))) + 1
        ranks.append(int(hits[0]))
        for k in recalls: recalls[k].append(float((hits<=k).sum()/len(ids)))
    metrics = {f'recall_at_{k}':float(np.mean(v)) for k,v in recalls.items()}
    metrics.update(mrr=float(np.mean(1/np.array(ranks))),queries=len(ranks),candidates=scores.shape[1])
    return metrics, ranks, order


def evaluate_retrieval(model, pairs, tokenizer, device, cfg, protocol):
    n = protocol['eval_batch_size']; temp = protocol['eval_temperature']
    start = perf_counter()
    q = encode(model,tokenizer,[p['query'] for p in pairs],cfg['query_length'],device,n)
    c = encode(model,tokenizer,[p['code'] for p in pairs],cfg['code_length'],device,n)
    scores = q @ c.T
    if not torch.isfinite(scores).all(): raise FloatingPointError('Non-finite validation similarity scores')
    metrics, _, _ = ranking(scores.numpy(),[[i] for i in range(len(pairs))])
    # Common loss for cross-run comparison; native loss for within-run learning curves.
    def loss_for(batch, temperature):
        return sum(F.cross_entropy(scores[i:i+batch,i:i+batch]/temperature,torch.arange(min(batch,len(pairs)-i)),reduction='sum').item()
                   for i in range(0,len(pairs),batch))/len(pairs)
    loss=loss_for(n,temp)
    native=loss_for(cfg['batch_size'],cfg['temperature'])
    return {**metrics,'validation_loss':loss,'validation_loss_native':native,'validation_seconds':perf_counter()-start}
