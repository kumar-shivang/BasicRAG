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


def test_scoped_retrieval_and_filename_resolution(tmp_path):
    c = Corpus(tmp_path/'db.sqlite', Fake(), 'fake')
    for doc, text in (
        ('/old/Books/Backup Exec.pdf', 'apple invoice ABC123'),
        ('/old/Books/Other.pdf', 'apple invoice DEF456'),
    ):
        path = tmp_path / 'source.txt'
        path.write_text(text)
        c.index(path, LocalOCR(), doc=doc)
    assert c.read('/mistyped/backup exec.PDF', 1)[0]['text'].endswith('ABC123')
    assert c.resolve_document('Backup Exec') == '/old/Books/Backup Exec.pdf'
    for retrieve in (c.search, c.semantic, c.hybrid):
        assert [row['doc'] for row in retrieve('apple invoice', document_id='Other.pdf')] == ['/old/Books/Other.pdf']
    # A write from another connection must invalidate the dense index cache.
    other = Corpus(tmp_path/'db.sqlite', Fake(), 'fake')
    path.write_text('grape invoice XYZ789')
    other.index(path, LocalOCR(), doc='/old/Books/Other.pdf')
    assert c.semantic('grape', document_id='Other.pdf')[0]['text'].endswith('XYZ789')


def test_hybrid_first_pass_can_cover_multiple_sources(tmp_path):
    class Scorer:
        def score(self, query, texts):
            return [float('strong' in text.lower()) for text in texts]

    corpus = Corpus(tmp_path/'db.sqlite', Fake(), 'fake', reranker=Scorer())
    a = tmp_path/'a.txt'
    a.write_text('Strong evidence about apple. ' * 160)
    b = tmp_path/'b.txt'
    b.write_text('A distinct account of apple from another source.')
    for path in (a, b):
        corpus.index(path, LocalOCR())
    regular = corpus.hybrid('apple', k=2)
    assert {item['doc'] for item in regular} == {str(a)}
    broad = corpus.hybrid('apple', k=2, diversify=True)
    assert {item['doc'] for item in broad} == {str(a), str(b)}
