"""Training with the original directional query-to-code InfoNCE objective."""
import torch
import torch.nn.functional as F
from .tokenization import tokenize_batch


def train_one_epoch(model, data_loader, tokenizer, optimizer, device, cfg, scheduler=None):
    model.train(); total_loss=0.; total_examples=0; steps=0
    for batch in data_loader:
        q=tokenize_batch(tokenizer,batch['query'],cfg['query_length'],device)
        c=tokenize_batch(tokenizer,batch['code'],cfg['code_length'],device)
        qv=model(q['input_ids'],q['attention_mask']); cv=model(c['input_ids'],c['attention_mask'])
        logits=qv @ cv.T / cfg['temperature']; n=logits.shape[0]
        loss=F.cross_entropy(logits,torch.arange(n,device=device))
        if not torch.isfinite(loss): raise FloatingPointError('Non-finite training loss')
        optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step()
        if scheduler is not None: scheduler.step()
        total_loss+=loss.item()*n; total_examples+=n; steps+=1
    if not total_examples: raise ValueError('Empty training set')
    return total_loss/total_examples,steps
