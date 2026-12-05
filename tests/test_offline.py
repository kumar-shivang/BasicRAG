import pytest
from basicrag.decision import D1DecisionModel
from basicrag.offline import offline_env, generation_session, embedding_identity
from basicrag import offline
import json
import sys
from types import SimpleNamespace

class FakeD1:
    def __init__(self,choice,confidence): self.choice=choice; self.confidence=confidence; self.calls=[]
    def system_one(self,state,questions):
        self.calls.append((state,questions))
        return {'answers':{name:{'choice':self.choice,'confidence':self.confidence} for name in questions},'usage':{'output_tokens':0}}

def test_route_uses_choice_not_generation(tmp_path):
    model=FakeD1('tabular',.92)
    d=D1DecisionModel(tmp_path,model=model).route('Revenue in report.pdf?', ['/x/report.pdf'])
    assert d.mode=='tabular' and d.document_ids==['/x/report.pdf']
    assert model.calls[0][1]['route']['type']=='choice'

def test_weak_direct_cannot_bypass_retrieval(tmp_path):
    assert D1DecisionModel(tmp_path,model=FakeD1('direct',.99)).route('What is revenue?',[]).mode=='multihop'

def test_low_confidence_gate(tmp_path):
    assert not D1DecisionModel(tmp_path,model=FakeD1('sufficient',.6)).assess('Revenue?','Data').sufficient
    assert D1DecisionModel(tmp_path,model=FakeD1('sufficient',.95)).assess('Revenue?','Data').sufficient

@pytest.mark.parametrize('decisions, expected', [
    ([('supported', .91)], True),
    ([('unsupported', .8)], False),
    ([('supported', .56), ('entailed', .65), ('no', .81)], True),
    ([('supported', .69), ('unproven', .64)], False),
    ([('supported', .7), ('entailed', .73), ('yes', .66)], False),
])
def test_borderline_claim_requires_corroboration(tmp_path, monkeypatch, decisions, expected):
    decision = D1DecisionModel(tmp_path)
    choices = iter(decisions)
    monkeypatch.setattr(decision, '_choose', lambda *args: next(choices))
    sources = [{'doc': 'report.pdf', 'quote': 'Title page', 'passage': 'Title page'}]
    assert decision.verify_claim('Who wrote it?', 'A wrote it.', sources) is expected
    assert next(choices, None) is None

def test_summary_without_resolved_scope(tmp_path):
    assert D1DecisionModel(tmp_path,model=FakeD1('summary',.9)).route('Summarize report', ['a.pdf','b.pdf']).mode=='multihop'

def test_unload_on_exception(monkeypatch):
    events=[]
    monkeypatch.setattr(offline,'installed_model',lambda:True)
    monkeypatch.setattr(offline,'unload_llm',lambda:events.append('unload'))
    monkeypatch.setitem(sys.modules,'langchain_ollama',SimpleNamespace(ChatOllama=lambda **kw:kw))
    with pytest.raises(RuntimeError):
        with generation_session() as m:
            assert m['base_url']=='http://127.0.0.1:11434'
            assert m['reasoning'] is False
            raise RuntimeError('failed')
    assert events==['unload']

def test_manifest(tmp_path):
    (tmp_path/'manifest.json').write_text(json.dumps({'embedding':{'repo':'qwen','revision':'abc'}}))
    assert 'abc' in embedding_identity(tmp_path)

def test_offline_flags(monkeypatch):
    import os
    for key in ('HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE','HF_HUB_DISABLE_TELEMETRY','LANGSMITH_TRACING','LANGCHAIN_TRACING_V2','DO_NOT_TRACK','NO_PROXY','no_proxy'):
        monkeypatch.delenv(key,raising=False)
    offline_env()
    assert os.environ['HF_HUB_OFFLINE']=='1' and os.environ['LANGSMITH_TRACING']=='false'


def test_cuda_embeddings_use_the_residency_manager(tmp_path, monkeypatch):
    from basicrag.local_models import LocalEmbedder
    from basicrag.residency import Residency

    manager = Residency()
    events = []

    class FakeVectors(list):
        def tolist(self):
            return [value.tolist() for value in self]

    class FakeSentenceTransformer:
        def __init__(self, path, *, device, **kwargs):
            events.append(device)

        def encode(self, texts, **kwargs):
            assert manager.active == {"embedding"}
            return FakeVectors(SimpleNamespace(tolist=lambda: [1.0]) for _ in texts)

    monkeypatch.setitem(sys.modules, "sentence_transformers", SimpleNamespace(
        SentenceTransformer=FakeSentenceTransformer,
    ))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        cuda=SimpleNamespace(empty_cache=lambda: events.append("empty_cache")),
    ))

    embedder = LocalEmbedder(tmp_path, device="cuda", manager=manager)
    assert embedder.embed_documents(["sample"]) == [[1.0]]
    assert embedder.embed_query("sample") == [1.0]
    assert manager.models["embedding"].resident()
    manager.models["embedding"].unload()
    assert not manager.models["embedding"].resident()
    assert events == ["cuda", "empty_cache"]


def test_cuda_reranker_is_managed(tmp_path, monkeypatch):
    from basicrag.local_models import LocalReranker
    from basicrag.residency import Residency

    manager = Residency()
    events = []

    class FakeCrossEncoder:
        def __init__(self, path, *, device, **kwargs):
            events.append(device)

        def predict(self, pairs, **kwargs):
            assert manager.active == {'reranker'}
            return [0.5 for _ in pairs]

    monkeypatch.setitem(sys.modules, 'sentence_transformers', SimpleNamespace(CrossEncoder=FakeCrossEncoder))
    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(
        cuda=SimpleNamespace(empty_cache=lambda: events.append('empty_cache')),
    ))
    reranker = LocalReranker(tmp_path, device='cuda', manager=manager)
    assert reranker.score('query', ['passage']) == [0.5]
    manager.models['reranker'].unload()
    assert not manager.models['reranker'].resident()
    assert events == ['cuda', 'empty_cache']
