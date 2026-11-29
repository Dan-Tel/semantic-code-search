"""Replacement augmentation with stable pair IDs and deterministic epoch sampling."""
import random
from .data import read_json, query_key


class QueryAugmentationDataset:
    def __init__(self, pairs, entries, count, seed=42):
        self.pairs, self.seed, self.epoch = pairs, seed, 0
        by_id = {p['id']: i for i,p in enumerate(pairs)}
        self.variants = {}
        for e in entries:
            if e['id'] not in by_id: continue
            i = by_id[e['id']]
            if e['expected_query'] != pairs[i]['query'] or i in self.variants:
                raise ValueError('Invalid augmentation entry')
            variants = e['paraphrases']
            if not variants or any(not isinstance(v,str) or not v.strip() for v in variants):
                raise ValueError('Invalid paraphrase')
            self.variants[i] = [pairs[i]['query'], *variants]
            if len(self.variants) == count: break
        if len(self.variants) != count:
            raise ValueError(f'Only {len(self.variants)} eligible paraphrased pairs, need {count}. Run augment command.')

    def __len__(self): return len(self.pairs)

    def __getitem__(self, index):
        p = dict(self.pairs[index])
        if index in self.variants:
            p['query'] = random.Random(f'{self.seed}:{self.epoch}:{index}').choice(self.variants[index])
        return p


def migrate_legacy(pairs, path):
    by_index = {p['source_index']: p for p in pairs}
    seen = set(); output = []
    for e in read_json(path):
        p = by_index.get(e['index'])
        if not p or p['query'] != e['expected_query'] or p['id'] in seen: continue
        seen.add(p['id']); output.append(dict(id=p['id'], expected_query=p['query'], paraphrases=e['paraphrases']))
    return output
