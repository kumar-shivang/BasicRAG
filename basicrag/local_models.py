"""Lazy local retrieval providers."""
from langchain_core.embeddings import Embeddings
from pathlib import Path

class LocalEmbedder(Embeddings):
    def __init__(self, path, *, device="cpu", manager=None):
        self.path = Path(path)
        self.device = device
        self.manager = manager if device == "cuda" else None
        self._model = None
        if self.manager is not None:
            self.manager.register("embedding", self.unload, lambda: self._model is not None)

    def unload(self):
        self._model = None
        if self.device == "cuda":
            import torch
            torch.cuda.empty_cache()

    def _get(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model=SentenceTransformer(str(self.path.resolve()),device=self.device,local_files_only=True,trust_remote_code=False)
            self._model.max_seq_length=2048
        return self._model

    def _encode(self, texts):
        def encode():
            return self._get().encode(texts, batch_size=16, normalize_embeddings=True)

        if self.manager is not None:
            return self.manager.run("embedding", encode)
        return encode()

    def embed_documents(self,texts):
        if not texts: return []
        return self._encode(texts).tolist()
    def embed_query(self,text):
        prompt='Instruct: Given a search query, retrieve relevant passages that answer the query\nQuery: '
        return self._encode([prompt+text])[0].tolist()

class LocalReranker:
    def __init__(self, path, *, device='cpu', manager=None):
        self.path = Path(path)
        self.device = device
        self.manager = manager if device == 'cuda' else None
        self._model = None
        if self.manager is not None:
            self.manager.register('reranker', self.unload, lambda: self._model is not None)

    def unload(self):
        self._model = None
        if self.device == 'cuda':
            import torch
            torch.cuda.empty_cache()

    def _score(self, query, texts):
        if self._model is None:
            from sentence_transformers import CrossEncoder
            self._model = CrossEncoder(str(self.path.resolve()), device=self.device,
                                       local_files_only=True, trust_remote_code=False, max_length=1024)
        return [float(score) for score in self._model.predict([(query, text) for text in texts], batch_size=8)]

    def score(self, query, texts):
        if not texts:
            return []
        if self.manager is not None:
            return self.manager.run('reranker', lambda: self._score(query, texts))
        return self._score(query, texts)
