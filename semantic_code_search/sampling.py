"""Epoch-seeded TF-IDF hard-negative batching; each example appears exactly once."""
import math
import random
from sklearn.feature_extraction.text import TfidfVectorizer


class HardNegativeBatchSampler:
    def __init__(self, pairs, batch_size, seed, pool_size=1024):
        self.size, self.batch_size, self.seed = len(pairs), batch_size, seed
        self.pool_size = max(pool_size, batch_size)
        self.epoch = 0
        self.vectors = TfidfVectorizer(ngram_range=(1, 2), min_df=1).fit_transform([p['query'] for p in pairs])

    def __len__(self):
        return math.ceil(self.size / self.batch_size)

    def __iter__(self):
        order = list(range(self.size)); random.Random(self.seed + self.epoch).shuffle(order)
        pending = []
        for start in range(0, self.size, self.pool_size):
            pool = order[start:start+self.pool_size]
            block = self.vectors[pool]; similarities = (block @ block.T).tocsr()
            remaining = set(range(len(pool)))
            for anchor in range(len(pool)):
                if anchor not in remaining: continue
                remaining.remove(anchor); pending.append(pool[anchor])
                if len(pending) < self.batch_size:
                    row = similarities.getrow(anchor)
                    for score, neighbor in sorted(zip(row.data, row.indices), key=lambda x: (-x[0], x[1])):
                        if score > 0 and neighbor in remaining:
                            remaining.remove(neighbor); pending.append(pool[neighbor]); break
                if len(pending) == self.batch_size:
                    yield pending; pending = []
        if pending: yield pending
