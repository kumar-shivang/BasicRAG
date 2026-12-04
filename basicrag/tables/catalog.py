import csv
import hashlib
import json
import re
import sqlite3
from pathlib import Path
from .profile import profile
from ..retrieval import cosine, fuse

class TableCatalog:
    def __init__(self, db, root, embedder, reranker=None):
        self.db=db; self.root=Path(root); self.embedder=embedder; self.reranker=reranker
        self.root.mkdir(parents=True,exist_ok=True)
        db.executescript('''CREATE TABLE IF NOT EXISTS tables_catalog(id TEXT PRIMARY KEY, doc TEXT, text TEXT, metadata TEXT, vector TEXT);
        CREATE VIRTUAL TABLE IF NOT EXISTS table_fts USING fts5(id UNINDEXED,text);
        CREATE TABLE IF NOT EXISTS table_index_status(doc TEXT PRIMARY KEY,status TEXT);''')
    def replace(self, doc, tables):
        prepared=[]
        for i,t in enumerate(tables):
            meta=profile(t)
            raw={'headers':t.headers,'rows':t.rows,'pages':t.pages,'caption':t.caption,'provenance':t.provenance}
            ident=hashlib.sha256(json.dumps([doc,i,raw],sort_keys=True,ensure_ascii=False).encode()).hexdigest()
            meta.update({'id':ident,'doc':doc,'pages':t.pages,'caption':t.caption,'row_count':len(t.rows)})
            text='\n'.join([Path(doc).name,t.caption, ' | '.join(t.headers), ' | '.join(f"{c['header']}: {c['role']} {c['unit'] or ''}" for c in meta['columns']), *[' | '.join(r) for r in t.rows[:3]]])
            folder=self.root/ident; folder.mkdir(exist_ok=True)
            (folder/'raw.json').write_text(json.dumps(raw,ensure_ascii=False,indent=2),encoding='utf-8')
            (folder/'metadata.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
            with (folder/'table.csv').open('w',newline='',encoding='utf-8') as f:
                writer=csv.writer(f); writer.writerow(t.headers); writer.writerows(t.rows)
            prepared.append((ident,doc,text,json.dumps(meta)))
        vectors=self.embedder.embed_documents([x[2] for x in prepared]) if prepared else []
        if len(vectors)!=len(prepared): raise ValueError('Embedding count mismatch')
        with self.db:
            self.db.execute('DELETE FROM table_fts WHERE id IN (SELECT id FROM tables_catalog WHERE doc=?)',(doc,))
            self.db.execute('DELETE FROM tables_catalog WHERE doc=?',(doc,))
            self.db.executemany('INSERT INTO tables_catalog VALUES (?,?,?,?,?)',[(*x,json.dumps(v)) for x,v in zip(prepared,vectors,strict=True)])
            self.db.executemany('INSERT INTO table_fts VALUES (?,?)',[(x[0],x[2]) for x in prepared])
            self.db.execute('INSERT OR REPLACE INTO table_index_status VALUES (?,?)',(doc,'indexed'))
        return len(prepared)
    def invalidate(self,doc):
        with self.db:
            self.db.execute('DELETE FROM table_fts WHERE id IN (SELECT id FROM tables_catalog WHERE doc=?)',(doc,))
            self.db.execute('DELETE FROM tables_catalog WHERE doc=?',(doc,))
            self.db.execute('INSERT OR REPLACE INTO table_index_status VALUES (?,?)',(doc,'pending_or_failed'))
    def status(self):
        return [{"doc":r[0],"status":r[1]} for r in self.db.execute("SELECT doc,status FROM table_index_status ORDER BY doc")]
    def describe(self, ident):
        r=self.db.execute('SELECT metadata FROM tables_catalog WHERE id=?',(ident,)).fetchone()
        if not r: raise ValueError('Unknown table ID')
        return json.loads(r[0])
    def raw(self,ident):
        self.describe(ident) # no arbitrary paths
        return json.loads((self.root/ident/'raw.json').read_text(encoding='utf-8'))
    def search(self,query,k=8,quantitative=False,strategy="hybrid"):
        if strategy not in ("bm25","dense","hybrid"): raise ValueError("Unknown retrieval strategy")
        tokens=re.findall(r'\w+',query); rows=list(self.db.execute('SELECT * FROM tables_catalog'))
        eligible={r['id']:r for r in rows if not quantitative or json.loads(r['metadata'])['has_quantitative_data']}
        if not eligible: return []
        def item(r): return {'id':r['id'],'text':r['text'],'metadata':json.loads(r['metadata'])}
        n=max(30,k*3); lexical=[]
        if tokens and strategy != "dense":
            expression=' OR '.join('"'+t+'"' for t in tokens)
            lexical=[item(eligible[r[0]]) for r in self.db.execute('SELECT id FROM table_fts WHERE table_fts MATCH ? ORDER BY bm25(table_fts)',(expression,)) if r[0] in eligible][:n]
        if strategy == "bm25": return lexical[:k]
        q=self.embedder.embed_query(query)
        dense=[item(r) for r in sorted(eligible.values(),key=lambda r:cosine(q,json.loads(r['vector'])),reverse=True)[:n]]
        if strategy == "dense": return dense[:k]
        return fuse(query,[lexical,dense],k,self.reranker)
