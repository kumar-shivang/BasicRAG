import pytest
from basicrag.retrieval import fuse

class Rerank:
    def score(self,query,texts): return [float('needle' in t) for t in texts]

def test_rank_fusion_and_rerank():
    a={'id':'a','text':'ordinary'}; b={'id':'b','text':'needle'}
    assert fuse('q',[[a,b],[a]],2)[0]==a
    assert fuse('q',[[a,b],[a]],2,Rerank())[0]==b
    assert len(fuse('q',[[a],[a]],2))==1
