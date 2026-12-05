import argparse
import json
from pathlib import Path
from .offline import (offline_env, prepare, doctor, session_lock, generation_session,
                      embedding_identity, register_ollama, unload_model, resident_model, VISION_MODEL, ARTIFACTS)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--db',type=Path,default=Path('corpus.sqlite'))
    parser.add_argument('--models',type=Path,default=Path('models'))
    parser.add_argument('--embedding-device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--rerank-device', choices=['cpu', 'cuda'], default='cpu')
    sub=parser.add_subparsers(dest='command',required=True)
    idx=sub.add_parser('index'); idx.add_argument('paths',nargs='+',type=Path); idx.add_argument('--skip-tables',action='store_true'); idx.add_argument('--table-device',choices=['cpu','cuda'],default='cuda')
    idx.add_argument('--skip-captions',action='store_true')
    ask=sub.add_parser('ask'); ask.add_argument('question'); ask.add_argument('--decision-device',choices=['cpu','cuda'],default='cuda')
    ask.add_argument('--retrieval-workers', action='store_true',
                     help='Use independent agents for initial searches across named documents')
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
    if args.command == 'ask':
        manifest = json.loads((root/'manifest.json').read_text())
        if manifest.get('decision',{}).get('repo') != ARTIFACTS['decision'][0]:
            raise ValueError('Expected d1-2B artifacts; use a fresh --models directory and prepare')
    with session_lock():
        from .residency import Residency
        manager = Residency(); register_ollama(manager)
        from .local_models import LocalEmbedder, LocalReranker
        from .providers import LocalOCR
        from .store import Corpus
        from .tables.catalog import TableCatalog
        embeddings = LocalEmbedder(root/'embedding', device=args.embedding_device, manager=manager)
        reranker = LocalReranker(root/'reranker', device=args.rerank_device, manager=manager)
        corpus=Corpus(args.db,embeddings,embedding_identity(root),reranker)
        tables=TableCatalog(corpus.db,args.db.with_suffix('.tables'),embeddings,reranker)
        try:
            if args.command=='index':
                from .tables.extractor import IsolatedDoclingExtractor
                extractor=IsolatedDoclingExtractor(root/'docling',args.table_device)
                import tempfile
                from .captions import CaptionedOCR, OllamaCaptioner
                captioner = OllamaCaptioner(manager)
                for path in args.paths:
                    doc=str(path.resolve()); tables.invalidate(doc)
                    with tempfile.TemporaryDirectory() as tmp:
                        raw, figures = [], []
                        suffix = path.suffix.lower()
                        if suffix == '.pdf' and (not args.skip_tables or not args.skip_captions):
                            raw, figures = extractor.extract_document(path, Path(tmp), pictures=not args.skip_captions,
                                tables=not args.skip_tables, manager=manager)
                        elif suffix in {'.png','.jpg','.jpeg','.webp','.bmp','.tif','.tiff'} and not args.skip_captions:
                            figures = [{'id':1,'page':1,'path':str(path.resolve())}]
                        corpus.index(path,CaptionedOCR(LocalOCR(),figures,captioner),doc)
                        if suffix != '.pdf' or not args.skip_tables:
                            count=tables.replace(doc,raw); print(f'{doc}: {count} tables, {len(figures)} captions')
                        else: print(f'{doc}: table extraction skipped, {len(figures)} captions')
            else:
                from .decision import D1DecisionModel
                from .workflow import build_graph
                with generation_session(manager) as model:
                    result=build_graph(corpus,D1DecisionModel(root/'decision',device=args.decision_device,manager=manager),model,tables=tables,agent_model=model,
                                       max_evidence_chars=16000,max_scan_chars=16000,max_rounds=4,max_calls=12,
                                       retrieval_workers=args.retrieval_workers).invoke({'question':args.question},config={'recursion_limit':64})
                    print(result['answer']); print(json.dumps(result['trace']))
        finally:
            corpus.db.close()
            if args.command == 'index' and not args.skip_captions:
                try:
                    if resident_model(VISION_MODEL): unload_model(VISION_MODEL)
                except Exception as exc:
                    print(f'Warning: VLM unload failed: {exc}')

if __name__=="__main__": main()
