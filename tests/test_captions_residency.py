from pathlib import Path
import pytest
from basicrag.captions import add_captions, CaptionedOCR
from basicrag.residency import Residency, ManagedChat

class FakeCaptioner:
    def caption(self, path): return f'Chart {path.name}'


def test_captions_are_added_before_chunking_and_preserve_page():
    class OCR:
        def extract(self, path): return ['first page', 'second page']
    ocr = CaptionedOCR(OCR(), [{'id':7,'page':2,'path':'chart.png'}], FakeCaptioner())
    assert ocr.extract(Path('doc.pdf')) == ['first page', 'second page\n\n<IMAGE-CAPTION>\nGenerated figure 7, page 2: Chart chart.png\n</IMAGE-CAPTION>\n']


def test_caption_invalid_page_fails():
    with pytest.raises(ValueError):
        add_captions(['text'], [{'page':2,'id':1,'path':'x'}], FakeCaptioner())


def test_oom_evicts_only_lru_idle_and_retries_once():
    m = Residency(); events = []; loaded = {'old','new','current'}
    def unload(name): events.append(name); loaded.remove(name)
    for name in sorted(loaded):
        m.register(name, lambda n=name: unload(n), lambda n=name: n in loaded)
    m.run('old',lambda: None); m.run('new',lambda: None)
    def operation():
        events.append('try')
        if 'old' in loaded: raise RuntimeError('CUDA out of memory')
        return 42
    assert m.run('current',operation) == 42
    assert events == ['try','old','try'] and loaded == {'new','current'}


def test_oom_without_idle_model_fails():
    m = Residency(); calls=[]
    m.register('active',lambda: pytest.fail('Cannot evict active'), lambda: True)
    def fail(): calls.append(1); raise RuntimeError('CUDA out of memory')
    with pytest.raises(RuntimeError,match='out of memory'): m.run('active',fail)
    assert len(calls)==1 and not m.active


def test_second_oom_propagates_without_more_evictions():
    m = Residency(); events=[]
    m.register('a',lambda: events.append('a'),lambda: True)
    m.register('b',lambda: events.append('b'),lambda: True)
    def fail(): events.append('try'); raise RuntimeError('CUDA out of memory')
    with pytest.raises(RuntimeError,match='out of memory'): m.run('current',fail)
    assert events==['try','a','try']


def test_non_oom_propagates():
    m=Residency(); m.register('idle',lambda:pytest.fail('Unexpected eviction'),lambda:True)
    def fail(): raise ValueError('bad schema')
    with pytest.raises(ValueError,match='bad schema'): m.run('current',fail)


def test_tool_bound_chat_keeps_oom_wrapper():
    class Model:
        def bind_tools(self, tools): return self
        def invoke(self, msg): return msg
    m = Residency(); chat=ManagedChat(Model(),m,'text').bind_tools([])
    assert chat.invoke('test')=='test' and m.clock==1
