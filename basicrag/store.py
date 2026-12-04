import hashlib
import json
import math
import re
import sqlite3
from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter
from .providers import OCR, Embeddings

class Corpus:
    def __init__(self, db: Path, embedder: Embeddings, embedding_id: str):
        self.db = sqlite3.connect(db)
        self.db.row_factory = sqlite3.Row
        self.embedder = embedder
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
        return doc

    def catalog(self):
        return [r[0] for r in self.db.execute('SELECT DISTINCT doc FROM pages ORDER BY doc')]

    def read(self, doc: str, page: int):
        return [dict(r) for r in self.db.execute('SELECT * FROM pages WHERE doc=? AND page=?',(doc,page))]

    def scan(self, docs=None):
        for r in self.db.execute('SELECT * FROM pages ORDER BY doc,page'):
            if not docs or r['doc'] in docs: yield dict(r)

    def search(self, query: str, k=8):
        tokens = re.findall(r'\w+',query)
        if not tokens: return []
        expression = ' OR '.join('"'+t+'"' for t in tokens)
        return [dict(r) for r in self.db.execute('SELECT c.id,c.doc,c.page,c.start,c.text FROM lexical JOIN chunks c ON c.id=lexical.id WHERE lexical MATCH ? ORDER BY bm25(lexical) LIMIT ?', (expression,k))]

    def semantic(self, query: str, k=8):
        q = self.embedder.embed_query(query)
        def score(row):
            v=json.loads(row['vector'])
            if len(v)!=len(q): raise ValueError('Vector dimension mismatch')
            return sum(a*b for a,b in zip(q,v))/(math.sqrt(sum(a*a for a in q)*sum(b*b for b in v)) or 1)
        rows=sorted(self.db.execute('SELECT * FROM chunks'),key=score,reverse=True)[:k]
        return [{key:r[key] for key in ('id','doc','page','start','text')} for r in rows]

    def hybrid(self, query: str, k=8):
        scores, items = {}, {}
        for results in (self.search(query,k*2),self.semantic(query,k*2)):
            for rank,r in enumerate(results,1):
                items[r['id']]=r
                scores[r['id']]=scores.get(r['id'],0)+1/(60+rank)
        return [items[i] for i in sorted(scores,key=scores.get,reverse=True)[:k]]
