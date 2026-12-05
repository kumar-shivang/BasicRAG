import hashlib
import json
import re
import sqlite3
from collections import Counter
from pathlib import Path

import numpy as np
from langchain_text_splitters import RecursiveCharacterTextSplitter
from .providers import OCR
from langchain_core.embeddings import Embeddings
from .retrieval import fuse


COMMON_QUERY_WORDS = frozenset(
    "a an and are as at be been between by can compare describe discuss do does explain "
    "for from how in into is it its of on or should that the their these this those to "
    "was were what when where which who why with would".split()
)


def mentioned_documents(question: str, documents: list[str]) -> list[str]:
    """Resolve distinct two-word or longer title fragments without guessing ties."""
    words = re.findall(r'[^\W_]+', question.casefold())
    haystack = ' ' + ' '.join(words) + ' '
    aliases = {}
    for doc in documents:
        title = re.findall(r'[^\W_]+', Path(doc).stem.casefold())
        for start in range(len(title) - 1):
            if title[start] in COMMON_QUERY_WORDS:
                continue
            for end in range(start + 2, len(title) + 1):
                if title[end - 1] in COMMON_QUERY_WORDS:
                    continue
                phrase = ' '.join(title[start:end])
                if f' {phrase} ' in haystack:
                    aliases.setdefault(phrase, set()).add(doc)
    matched = {next(iter(ids)) for ids in aliases.values() if len(ids) == 1}
    return [doc for doc in documents if doc in matched]


class Corpus:
    def __init__(self, db: Path, embedder: Embeddings, embedding_id: str, reranker=None):
        self.db = sqlite3.connect(db)
        self.db.row_factory = sqlite3.Row
        self.embedder = embedder
        self.reranker = reranker
        self._dense_index = None
        self.db.executescript('''
        CREATE TABLE IF NOT EXISTS settings(key TEXT PRIMARY KEY, value TEXT);
        CREATE TABLE IF NOT EXISTS pages(doc TEXT, page INTEGER, text TEXT, PRIMARY KEY(doc,page));
        CREATE TABLE IF NOT EXISTS chunks(id TEXT PRIMARY KEY, doc TEXT, page INTEGER, start INTEGER, text TEXT, vector TEXT);
        CREATE VIRTUAL TABLE IF NOT EXISTS lexical USING fts5(id UNINDEXED, text);
        ''')
        with self.db:
            self.db.execute('INSERT OR IGNORE INTO settings VALUES (?,?)', ('embedding', embedding_id))
        if self.db.execute("SELECT value FROM settings WHERE key='embedding'").fetchone()[0] != embedding_id:
            raise ValueError('Embedding configuration changed; use a new index or rebuild.')

    def index(self, path: Path, ocr: OCR, doc: str | None = None):
        doc = doc or str(path.resolve())
        pages = ocr.extract(path)
        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150, add_start_index=True)
        chunks = [(i, d.metadata['start_index'], d.page_content) for i,t in enumerate(pages,1) for d in splitter.create_documents([t])]
        vectors = self.embedder.embed_documents([c[2] for c in chunks]) if chunks else []
        if len(vectors) != len(chunks): raise ValueError('Embedding count mismatch')
        with self.db:
            self.db.execute('DELETE FROM lexical WHERE id IN (SELECT id FROM chunks WHERE doc=?)',(doc,))
            self.db.execute('DELETE FROM chunks WHERE doc=?',(doc,))
            self.db.execute('DELETE FROM pages WHERE doc=?',(doc,))
            self.db.executemany('INSERT INTO pages VALUES (?,?,?)',[(doc,i,t) for i,t in enumerate(pages,1)])
            for (page,start,text), vector in zip(chunks,vectors,strict=True):
                ident = hashlib.sha256(json.dumps([doc,page,start,text]).encode()).hexdigest()
                self.db.execute('INSERT INTO chunks VALUES (?,?,?,?,?,?)',(ident,doc,page,start,text,json.dumps(vector)))
                self.db.execute('INSERT INTO lexical VALUES (?,?)',(ident,text))
        self._dense_index = None
        return doc

    def catalog(self):
        return [r[0] for r in self.db.execute('SELECT DISTINCT doc FROM pages ORDER BY doc')]

    def resolve_document(self, name: str):
        documents = self.catalog()
        if name in documents:
            return name
        leaf = name.strip().replace('\\', '/').rsplit('/', 1)[-1].casefold()
        for naming in (lambda doc: Path(doc).name, lambda doc: Path(doc).stem):
            matches = [doc for doc in documents if naming(doc).casefold() == leaf]
            if len(matches) == 1:
                return matches[0]
            if matches:
                raise ValueError(f'Ambiguous document name: {name}. Use an indexed document ID.')
        mentioned = mentioned_documents(leaf, documents)
        if len(mentioned) == 1:
            return mentioned[0]
        raise ValueError(f'Unknown document: {name}. Use list_documents to find indexed names.')

    def read(self, doc: str, page: int):
        doc = self.resolve_document(doc)
        return [dict(r) for r in self.db.execute('SELECT * FROM pages WHERE doc=? AND page=?', (doc, page))]

    def scan(self, docs=None):
        for r in self.db.execute('SELECT * FROM pages ORDER BY doc,page'):
            if not docs or r['doc'] in docs: yield dict(r)

    def search(self, query: str, k=8, *, document_id=None):
        tokens = list(dict.fromkeys(re.findall(r'\w+', query.casefold())))
        if not tokens:
            return []
        focused = [token for token in tokens if token not in COMMON_QUERY_WORDS]
        expression = ' OR '.join(f'"{token}"' for token in focused or tokens)
        scope, params = '', [expression]
        if document_id is not None:
            scope = 'AND c.doc = ?'
            params.append(self.resolve_document(document_id))
        rows = self.db.execute(
            f'SELECT c.id,c.doc,c.page,c.start,c.text FROM lexical JOIN chunks c ON c.id=lexical.id '
            f'WHERE lexical MATCH ? {scope} ORDER BY bm25(lexical) LIMIT ?', (*params, k),
        )
        return [dict(row) for row in rows]

    def _dense_chunks(self):
        version = self.db.execute('PRAGMA data_version').fetchone()[0]
        if self._dense_index is None or self._dense_index[0] != version:
            rows, vectors = [], []
            for row in self.db.execute('SELECT id,doc,page,start,text,vector FROM chunks ORDER BY rowid'):
                rows.append({key: row[key] for key in ('id', 'doc', 'page', 'start', 'text')})
                vectors.append(json.loads(row['vector']))
            matrix = np.asarray(vectors, dtype=np.float32)
            if rows:
                norms = np.linalg.norm(matrix, axis=1, keepdims=True)
                matrix /= np.where(norms > 0, norms, 1)
            self._dense_index = version, rows, matrix
        return self._dense_index[1:]

    def semantic(self, query: str, k=8, *, document_id=None, max_per_document=None):
        rows, matrix = self._dense_chunks()
        if not rows or k <= 0:
            return []
        positions = np.arange(len(rows))
        if document_id is not None:
            doc = self.resolve_document(document_id)
            positions = positions[[row['doc'] == doc for row in rows]]
        q = np.asarray(self.embedder.embed_query(query), dtype=np.float32)
        if q.shape != (matrix.shape[1],):
            raise ValueError('Vector dimension mismatch')
        scores = matrix @ (q / (np.linalg.norm(q) or 1))
        ranked = positions[np.argsort(-scores[positions], kind='stable')]
        if max_per_document is None:
            return [dict(rows[position]) for position in ranked[:k]]
        selected, counts = [], Counter()
        for position in ranked:
            row = rows[position]
            if counts[row['doc']] < max_per_document:
                selected.append(dict(row))
                counts[row['doc']] += 1
                if len(selected) >= k:
                    break
        return selected

    def hybrid(self, query: str, k=8, *, document_id=None, diversify=False):
        n = max(30, k*3)
        rankings = [self.search(query, n, document_id=document_id),
                    self.semantic(query, n, document_id=document_id, max_per_document=4 if diversify else None)]
        return fuse(query, rankings, k, self.reranker, diversify=diversify)
