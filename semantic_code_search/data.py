"""Pinned CodeSearchNet snapshots, nested training subsets and provenance."""
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    tmp.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def clean_documentation(text):
    text = re.sub(r'#endregion\b|#region[^\r\n]*', ' ', text or '', flags=re.I)
    text = re.sub(r'https?://\S+', ' ', text)
    text = re.sub(r'(?:^|\s)@\w+\b.*$', ' ', text)
    return re.sub(r'\s+', ' ', text).strip().rstrip(' :;,')


def create_pair(example, source_index):
    query = clean_documentation(example['func_documentation_string'])
    code = (example['func_code_string'] or '').strip()
    if not code or len(query.split()) < 4:
        return None
    pair = dict(query=query, code=code, name=example.get('func_name') or '',
                repository=example.get('repository_name') or '', source_index=source_index)
    pair['id'] = digest([pair['repository'], code, query])
    return pair


def code_key(code):
    # Conservative lexical fingerprint: catches formatting-only variants, not semantic clones.
    return digest(re.sub(r'\s+', '', code))


def query_key(query):
    return re.sub(r'\s+', ' ', query).strip().casefold()


def prepare(cfg, root=ROOT):
    from datasets import load_dataset
    from huggingface_hub import HfApi
    from .tokenization import train_tokenizer, load_tokenizer
    root = Path(root); data = root / 'data'; manifest_path = data / 'manifest.json'
    if not 1 <= cfg['tokenizer_pairs'] <= cfg['train_size'] or min(cfg['validation_size'],cfg['test_size'])<1:
        raise ValueError('Invalid dataset/tokenizer sizes')
    if manifest_path.exists():
        manifest = read_json(manifest_path)
        if manifest['settings'] != cfg:
            raise ValueError('Dataset settings changed. Move data/ and tokenizer.json before preparing a new snapshot.')
        for split in ('train', 'validation', 'test'):
            if file_hash(data / f'{split}.json') != manifest['files'][split]['sha256']:
                raise ValueError(f'Corrupted snapshot: {split}')
        if file_hash(root / 'artifacts/tokenizer.json') != manifest['tokenizer_sha256']:
            raise ValueError('Tokenizer differs from prepared manifest')
        return manifest
    revision = HfApi().dataset_info(cfg['name'], revision=cfg['revision'] or 'main').sha
    seen_code, seen_query, seen_repo = set(), set(), set()
    files, stats = {}, {}
    # Use official splits; never move examples between them. Drop overlap with earlier splits.
    for split in ('train', 'validation', 'test'):
        ds = load_dataset(cfg['name'], cfg['language'], split=split, streaming=True, revision=revision)
        ds = ds.shuffle(seed=cfg['seed'], buffer_size=cfg['shuffle_buffer'])
        rows, repositories = [], set(); valid_index = 0
        counts = dict(scanned=0, invalid=0, duplicates=0, repository_overlap=0)
        limit = cfg[f'{split}_size']
        for example in ds:
            counts['scanned'] += 1
            row = create_pair(example, valid_index)
            if row is None:
                counts['invalid'] += 1; continue
            valid_index += 1
            ck, qk = code_key(row['code']), query_key(row['query'])
            if row['repository'] and row['repository'] in seen_repo:
                counts['repository_overlap'] += 1; continue
            if ck in seen_code or qk in seen_query:
                counts['duplicates'] += 1; continue
            seen_code.add(ck); seen_query.add(qk)
            if row['repository']: repositories.add(row['repository'])
            rows.append(row)
            if len(rows) == limit: break
        if len(rows) != limit:
            raise ValueError(f'{split}: only {len(rows)} clean pairs, requested {limit}. Adjust sizes explicitly; no silent fallback.')
        seen_repo.update(repositories)
        path = data / f'{split}.json'; write_json(path, rows)
        files[split] = dict(sha256=file_hash(path), size=len(rows))
        stats[split] = dict(**counts, repositories=len(repositories), pairs=len(rows),
                            query_words_mean=sum(len(x['query'].split()) for x in rows)/len(rows),
                            code_chars_mean=sum(len(x['code']) for x in rows)/len(rows))
        print(split, stats[split], flush=True)
        if split == 'train':
            train_tokenizer(rows[:cfg['tokenizer_pairs']], cfg['vocab_size'], root / 'artifacts/tokenizer.json')
        # Dataset-wide length distribution; batches keep memory bounded.
        import numpy as np
        tokenizer=load_tokenizer(root/'artifacts/tokenizer.json')
        for field, limit_length in (('query',64),('code',256)):
            lengths=[]
            for i in range(0,len(rows),512):
                lengths.extend(tokenizer.lengths([r[field] for r in rows[i:i+512]]))
            arr=np.asarray(lengths)
            bins=[0,16,32,64,128,256,512,1024,2048, max(2049,int(arr.max())+1)]
            hist,_=np.histogram(arr,bins=bins)
            stats[split][field+'_token_lengths']={'mean':float(arr.mean()),'median':float(np.median(arr)),
                'p95':float(np.percentile(arr,95)), 'max':int(arr.max()),'reference_limit':limit_length,
                'truncation_rate':float(np.mean(arr>limit_length)),'bin_edges':bins,'counts':hist.tolist()}

    manifest = dict(settings=cfg, revision=revision, files=files, statistics=stats,
                    tokenizer_sha256=file_hash(root / 'artifacts/tokenizer.json'))
    write_json(manifest_path, manifest)
    return manifest


def load_snapshot(root, split):
    path = Path(root) / 'data' / f'{split}.json'
    manifest = read_json(Path(root) / 'data/manifest.json')
    if file_hash(path) != manifest['files'][split]['sha256']:
        raise ValueError(f'Snapshot hash mismatch: {split}')
    return read_json(path)
