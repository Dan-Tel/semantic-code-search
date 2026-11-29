"""Offline tests for final inference; no trained weights or Ollama required."""
import numpy as np
import pytest
import torch
from scripts.final_search import FinalCodeSearch
from semantic_code_search.chunking import pool_scores
from semantic_code_search.query_expansion import aggregate


def test_final_retrieval_matches_frozen_formula(monkeypatch):
    from scripts import final_search
    obj = FinalCodeSearch.__new__(FinalCodeSearch)
    obj.functions = [{'name': 'a'}, {'name': 'b'}]
    obj.device = torch.device('cpu')
    obj.mode = 'final'; obj.batch_size = 32; obj.tokenizer = None
    obj.selection = {'chunk_method': 'prefix_max_50', 'method': 'mean_25'}
    counts = np.array([2, 1]); qv = torch.tensor([[1., 0.], [0., 1.]])
    cv = torch.tensor([[.2, .8], [.6, .4], [.5, .2]])
    cv2 = torch.tensor([[.4, .6], [.5, .3], [.6, .1]])
    obj.index = [(torch.nn.Identity(), 64, x, counts) for x in [cv]*3+[cv2]*3]
    monkeypatch.setattr(obj, 'expand', lambda q: ['alternative'])
    monkeypatch.setattr(final_search, 'encode', lambda *args: qv)
    got = obj.retrieve('query', 2)
    expected = aggregate((pool_scores((qv@cv.T).numpy(), counts)['prefix_max_50'] +
                         pool_scores((qv@cv2.T).numpy(), counts)['prefix_max_50'])/2, [2])['mean_25'][0]
    assert [r['name'] for r in got] == [obj.functions[i]['name'] for i in np.argsort(-expected,kind='stable')]
    for r in got: assert r['score'] == pytest.approx(expected[0 if r['name']=='a' else 1])
    assert obj.alternatives == ['alternative']
    assert obj.retrieve('   ') == []


def test_chunking_mode_does_not_call_ollama(monkeypatch):
    from scripts import final_search
    obj=FinalCodeSearch.__new__(FinalCodeSearch); obj.mode='chunking'
    monkeypatch.setattr(final_search,'api',lambda *a: pytest.fail('unexpected Ollama request'))
    assert obj.expand('query') == []


def test_final_rejects_wrong_ollama_digest(monkeypatch):
    from scripts import final_search
    obj=FinalCodeSearch.__new__(FinalCodeSearch); obj.mode='final'
    obj.selection={'model':'qwen3:8b','model_digest':'expected'}
    monkeypatch.setattr(final_search,'api',lambda *a:{'models':[{'name':'qwen3:8b','digest':'other'}]})
    with pytest.raises(RuntimeError,match='digest'): obj.expand('query')
