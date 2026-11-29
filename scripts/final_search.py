"""Production adapter for the frozen E14/E15 neural retrieval algorithms.
No training data required; never modifies evaluation artifacts.
"""
from pathlib import Path
import numpy as np
import torch
from semantic_code_search.data import read_json, file_hash
from semantic_code_search.device import get_device
from semantic_code_search.model import create_model
from semantic_code_search.tokenization import load_tokenizer
from semantic_code_search.chunking import prepare_chunks, encode_chunks, pool_scores
from semantic_code_search.evaluation import encode
from semantic_code_search.query_expansion import PROMPT, api, generate_batch, aggregate


class FinalCodeSearch:
    """Index workspace functions and score them using six frozen encoders."""
    def __init__(self, root, functions, mode='final', batch_size=32, device=None):
        if mode not in ('final', 'chunking') or not functions or batch_size < 1:
            raise ValueError('Invalid retrieval mode, empty repository or batch size')
        self.root = Path(root)
        self.functions = list(functions)
        self.device = torch.device(device) if device else get_device()
        self.mode, self.batch_size = mode, batch_size
        self.selection = read_json(self.root/'results/evaluation/query_expansion/selection.json')
        chunk = read_json(self.root/'results/evaluation/chunking/selection.json')
        ensemble = read_json(self.root/'results/evaluation/ensemble/selection.json')
        s = self.selection
        self.members = s['run_ids']
        if (len(set(self.members)) != 6 or len(self.members) != 6 or
            ensemble['group'] != 'all6' or ensemble['method'] != 'mean_cosine' or
            s['method'] != 'mean_25' or s['prompt'] != PROMPT or
            s['chunk_method'] != 'prefix_max_50' or chunk['method'] != s['chunk_method'] or
            any(other['run_ids'] != self.members or other['checkpoint_sha256'] != s['checkpoint_sha256']
                or other['manifest_sha256'] != s['manifest_sha256'] for other in (chunk, ensemble))):
            raise ValueError('Selections do not match the frozen E13–E15 architecture')
        tok_path = self.root/'artifacts/tokenizer.json'
        tok_hash = file_hash(tok_path)
        self.tokenizer = load_tokenizer(tok_path)
        self.index = []
        layouts = {}
        codes = [f['code'] for f in functions]
        # Only one encoder resides on the accelerator at a time.
        for rid in self.members:
            p = self.root/'results/runs'/rid/'best.pt'
            if not p.is_file():
                raise FileNotFoundError(f'Missing frozen checkpoint: {p}. Copy all six best.pt files or choose single mode.')
            if file_hash(p) != s['checkpoint_sha256'][rid]:
                raise ValueError(f'Checkpoint hash mismatch: {rid}')
            ck = torch.load(p, map_location='cpu', weights_only=True)
            if ck['tokenizer_sha256'] != tok_hash:
                raise ValueError(f'Checkpoint/tokenizer mismatch: {rid}')
            cfg = ck['config']
            length = cfg['code_length']
            if length not in layouts:
                layouts[length] = prepare_chunks(self.tokenizer, codes, length)
            chunks, counts = layouts[length]
            model = create_model(self.tokenizer, cfg).to(self.device)
            model.load_state_dict(ck['model_state_dict'])
            cv = encode_chunks(model, self.tokenizer, chunks, self.device, batch_size)
            self.index.append((model.to('cpu'), cfg['query_length'], cv, counts))
            del ck
        self.chunk_count = len(layouts[next(iter(layouts))][0])
        self.alternatives = []

    def expand(self, query):
        if self.mode == 'chunking' or len(query) > 1500:
            return []
        # E15 only: query text, not repository code or target labels.
        base = 'http://127.0.0.1:11434'
        name = self.selection['model']
        tags = api(base, '/api/tags')['models']
        if not any(name in (m.get('name'), m.get('model')) and
                   m.get('digest') == self.selection['model_digest'] for m in tags):
            raise RuntimeError(f'Frozen Ollama model {name} (matching digest) required. Choose chunking mode for offline search.')
        return generate_batch(base, name, [query])[0]

    @torch.inference_mode()
    def retrieve(self, query, top_k=5):
        query = query.strip()
        if not query or top_k <= 0:
            return []
        self.alternatives = self.expand(query)
        queries = [query, *self.alternatives]
        scores = np.zeros((len(queries), len(self.functions)), dtype=np.float64)
        for model, length, cv, counts in self.index:
            model.to(self.device)
            try:
                qv = encode(model, self.tokenizer, queries, length, self.device, self.batch_size)
                raw = (qv @ cv.T).numpy()
                if not np.isfinite(raw).all():
                    raise ValueError('Non-finite neural similarity')
                scores += pool_scores(raw, counts)[self.selection['chunk_method']]/len(self.index)
            finally:
                model.to('cpu')
        final = aggregate(scores, [len(queries)])[self.selection['method']][0]
        order = np.argsort(-final, kind='stable')[:top_k]
        return [{**self.functions[i], 'score': float(final[i])} for i in order]
