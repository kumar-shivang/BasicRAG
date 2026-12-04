import argparse
import json
from pathlib import Path
from .offline import (offline_env, prepare, doctor, session_lock, generation_session,
                      embedding_identity, unload_llm, installed_model)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--db',type=Path,default=Path('corpus.sqlite'))
    parser.add_argument('--models',type=Path,default=Path('models'))
    sub=parser.add_subparsers(dest='command',required=True)
    idx=sub.add_parser('index'); idx.add_argument('paths',nargs='+',type=Path); idx.add_argument('--skip-tables',action='store_true'); idx.add_argument('--table-device',choices=['cpu','cuda'],default='cuda')
    sub.add_parser('ask').add_argument('question')
    sub.add_parser('prepare',help='Download artifacts on an internet-connected machine')
    check=sub.add_parser('doctor',help='Check offline artifacts and dependencies')
    check.add_argument('--offline',action='store_true')
    check.add_argument('--smoke',action='store_true',help='Run real local model and tool-call smoke tests')
    args=parser.parse_args(); root=args.models.resolve()
    if args.command=='prepare':
        with session_lock(): prepare(root)
        return
    offline_env()
    if args.command=='doctor':
        errors=doctor(root)
        for error in errors: print(error)
        if errors: raise SystemExit(1)
        print('Static offline checks passed.')
        if args.smoke:
            from .smoke import smoke
            with session_lock(): smoke(root)
        else: print('Inference smoke test still required.')
        return
    with session_lock():
        from .local_models import LocalEmbedder, LocalReranker
        from .providers import LocalOCR
        from .store import Corpus
        from .tables.catalog import TableCatalog
        embeddings=LocalEmbedder(root/'embedding'); reranker=LocalReranker(root/'reranker')
        corpus=Corpus(args.db,embeddings,embedding_identity(root),reranker)
        tables=TableCatalog(corpus.db,args.db.with_suffix('.tables'),embeddings,reranker)
        try:
            if args.command=='index':
                from .tables.extractor import IsolatedDoclingExtractor
                extractor=IsolatedDoclingExtractor(root/'docling',args.table_device)
                # Own sessions are serialized. Clear an idle LFM before GPU extraction.
                if args.table_device=='cuda' and not args.skip_tables and any(p.suffix.lower()=='.pdf' for p in args.paths):
                    if installed_model(): unload_llm()
                for path in args.paths:
                    doc=str(path.resolve()); tables.invalidate(doc)
                    corpus.index(path,LocalOCR(),doc)
                    if path.suffix.lower()=='.pdf' and not args.skip_tables:
                        count=tables.replace(doc,extractor.extract(path)); print(f'{doc}: {count} tables')
                    elif path.suffix.lower()!='.pdf':
                        tables.replace(doc,[]); print(doc)
                    else: print(f'{doc}: table extraction skipped')
            else:
                from .decision import D1DecisionModel
                from .workflow import build_graph
                with generation_session() as model:
                    result=build_graph(corpus,D1DecisionModel(root/'decision'),model,tables=tables,agent_model=model,
                                       max_evidence_chars=16000,max_scan_chars=16000,max_rounds=4,max_calls=12).invoke({'question':args.question},config={'recursion_limit':64})
                    print(result['answer']); print(json.dumps(result['trace']))
        finally: corpus.db.close()

if __name__=="__main__": main()
