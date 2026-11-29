"""Byte-level BPE; dynamic padding and truncation, no external pretrained weights."""
from pathlib import Path

SPECIAL = ['[PAD]', '[UNK]', '[CLS]', '[SEP]']


def train_tokenizer(pairs, vocab_size, path):
    from tokenizers import Tokenizer, models, pre_tokenizers, decoders, processors, trainers
    tokenizer = Tokenizer(models.BPE(unk_token='[UNK]'))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    trainer = trainers.BpeTrainer(vocab_size=vocab_size, min_frequency=2, special_tokens=SPECIAL,
                                  initial_alphabet=sorted(pre_tokenizers.ByteLevel.alphabet()))
    tokenizer.train_from_iterator((text for p in pairs for text in (p['query'], p['code'])), trainer=trainer)
    tokenizer.post_processor = processors.TemplateProcessing(single='[CLS] $A [SEP]', special_tokens=[
        (s, tokenizer.token_to_id(s)) for s in ('[CLS]', '[SEP]')])
    tokenizer.decoder = decoders.ByteLevel()
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True); tokenizer.save(str(path))


class CodeTokenizer:
    def __init__(self, tokenizer):
        self.backend = tokenizer
        self.pad_token_id, self.unk_token_id, self.cls_token_id, self.sep_token_id = (
            tokenizer.token_to_id(s) for s in SPECIAL)

    def __len__(self):
        return self.backend.get_vocab_size()

    def __call__(self, texts, padding=True, truncation=True, max_length=256, return_tensors='pt'):
        import torch
        self.backend.enable_truncation(max_length=max_length)
        self.backend.enable_padding(pad_id=self.pad_token_id, pad_token='[PAD]')
        enc = self.backend.encode_batch(list(texts))
        return {'input_ids': torch.tensor([x.ids for x in enc], dtype=torch.long),
                'attention_mask': torch.tensor([x.attention_mask for x in enc], dtype=torch.long)}

    def lengths(self, texts):
        self.backend.no_truncation(); self.backend.no_padding()
        return [len(x.ids) for x in self.backend.encode_batch(list(texts))]


def load_tokenizer(tokenizer_path):
    from tokenizers import Tokenizer
    return CodeTokenizer(Tokenizer.from_file(str(tokenizer_path)))


def tokenize_batch(tokenizer, texts, max_length, device):
    return {k: v.to(device) for k, v in tokenizer(list(texts), max_length=max_length).items()}
