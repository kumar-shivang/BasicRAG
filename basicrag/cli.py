import argparse
import json
import os
from pathlib import Path
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from .providers import LocalOCR, StructuredDecisionModel
from .store import Corpus
from .workflow import build_graph
from .retrieval import CrossEncoderReranker
from .tables.catalog import TableCatalog
from .tables.extractor import DoclingExtractor


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--db',type=Path,default=Path('corpus.sqlite'))
    parser.add_argument('--reranker',default=os.getenv('RERANKER_MODEL','cross-encoder/ms-marco-MiniLM-L6-v2'),help='Cross-encoder model or none')
    sub=parser.add_subparsers(dest='command',required=True)
    idx=sub.add_parser('index'); idx.add_argument('paths',nargs='+',type=Path); idx.add_argument('--skip-tables',action='store_true')
    sub.add_parser('ask').add_argument('question')
    args=parser.parse_args()
    model=os.getenv('EMBEDDING_MODEL','text-embedding-3-small')
    embeddings=OpenAIEmbeddings(model=model)
    reranker=None if args.reranker.lower()=='none' else CrossEncoderReranker(args.reranker)
    corpus=Corpus(args.db,embeddings,f'openai:{model}',reranker)
    tables=TableCatalog(corpus.db,args.db.with_suffix('.tables'),embeddings,reranker)
    if args.command=='index':
        extractor=DoclingExtractor()
        for path in args.paths:
            doc=str(path.resolve()); tables.invalidate(doc)
            corpus.index(path,LocalOCR(),doc)
            if path.suffix.lower()=='.pdf' and not args.skip_tables:
                count=tables.replace(doc,extractor.extract(path))
                print(f'{doc}: {count} tables')
            elif path.suffix.lower()!='.pdf':
                tables.replace(doc,[]); print(doc)
            else: print(f'{doc}: table extraction skipped')
    else:
        generator=ChatOpenAI(model=os.environ['ANSWER_MODEL'],temperature=0)
        decision=ChatOpenAI(model=os.getenv('DECISION_MODEL',os.environ['ANSWER_MODEL']),temperature=0)
        planner=ChatOpenAI(model=os.getenv('AGENT_MODEL',os.environ['ANSWER_MODEL']),temperature=0)
        result=build_graph(corpus,StructuredDecisionModel(decision),generator,tables=tables,agent_model=planner).invoke({'question':args.question},config={'recursion_limit':64})
        print(result['answer']); print(json.dumps(result['trace']))
