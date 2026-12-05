"""Shared ranking primitives; provider-independent cross-encoder interface."""
import math
from typing import Protocol

class Reranker(Protocol):
    def score(self, query: str, texts: list[str]) -> list[float]: ...

class CrossEncoderReranker:
    def __init__(self, model='cross-encoder/ms-marco-MiniLM-L6-v2'):
        self.model_name = model
        self._model = None
    def score(self, query, texts):
        if not texts: return []
        if self._model is None:
            from sentence_transformers import CrossEncoder
            self._model = CrossEncoder(self.model_name, trust_remote_code=False)
        return [float(s) for s in self._model.predict([(query, t) for t in texts])]

def cosine(q, v):
    if len(q) != len(v): raise ValueError('Vector dimension mismatch')
    return sum(a*b for a,b in zip(q,v))/(math.sqrt(sum(a*a for a in q)*sum(b*b for b in v)) or 1)

def fuse(query, rankings, k, reranker=None, *, diversify=False):
    scores, items = {}, {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, 1):
            ident = item['id']; items[ident] = item
            scores[ident] = scores.get(ident, 0) + 1/(60+rank)
    candidates = [items[i] for i in sorted(scores, key=scores.get, reverse=True)[:max(30,k)]]
    if reranker and candidates:
        values = reranker.score(query, [r['text'] for r in candidates])
        if len(values) != len(candidates) or not all(math.isfinite(v) for v in values):
            raise ValueError('Invalid reranker scores')
        candidates = [r for _,r in sorted(zip(values,candidates),key=lambda p:p[0],reverse=True)]
    if diversify:
        first_by_document, remaining = {}, []
        for item in candidates:
            doc = item['doc']
            if doc in first_by_document:
                remaining.append(item)
            else:
                first_by_document[doc] = item
        candidates = [*first_by_document.values(), *remaining]
    return candidates[:k]
