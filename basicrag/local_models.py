"""Lazy CPU retrieval providers; process exit releases their memory."""
from langchain_core.embeddings import Embeddings
from pathlib import Path

class LocalEmbedder(Embeddings):
    def __init__(self,path): self.path=Path(path); self._model=None
    def _get(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model=SentenceTransformer(str(self.path.resolve()),device='cpu',local_files_only=True,trust_remote_code=False)
            self._model.max_seq_length=2048
        return self._model
    def embed_documents(self,texts):
        if not texts: return []
        return self._get().encode(texts,batch_size=16,normalize_embeddings=True).tolist()
    def embed_query(self,text):
        prompt='Instruct: Given a search query, retrieve relevant passages that answer the query\nQuery: '
        return self._get().encode([prompt+text],normalize_embeddings=True)[0].tolist()

class LocalReranker:
    def __init__(self,path): self.path=Path(path); self._model=None
    def score(self,query,texts):
        if not texts: return []
        if self._model is None:
            from sentence_transformers import CrossEncoder
            self._model=CrossEncoder(str(self.path.resolve()),device='cpu',local_files_only=True,trust_remote_code=False,max_length=1024)
        return [float(s) for s in self._model.predict([(query,t) for t in texts],batch_size=8)]
