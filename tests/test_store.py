import pytest
pytest.importorskip("langchain_core")
pytest.importorskip("langchain_text_splitters")
from langchain_core.embeddings import Embeddings
from basicrag.store import Corpus
from basicrag.providers import LocalOCR

class Fake(Embeddings):
    def embed_query(self,text): return [float('apple' in text),1.0]
    def embed_documents(self,texts): return [self.embed_query(t) for t in texts]

def test_index_replaces_and_searches(tmp_path):
    p=tmp_path/'a.txt'; p.write_text('apple invoice ABC123')
    c=Corpus(tmp_path/'db.sqlite',Fake(),'fake')
    doc=c.index(p,LocalOCR())
    assert c.search('ABC123')[0]['doc']==doc
    assert c.hybrid('apple')[0]['page']==1
    p.write_text('banana'); c.index(p,LocalOCR())
    assert not c.search('ABC123')
    assert c.read(doc,1)[0]['text']=='banana'
