import argparse
import json
import os
from pathlib import Path
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from .providers import LocalOCR, StructuredDecisionModel
from .store import Corpus
from .workflow import build_graph

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--db',type=Path,default=Path('corpus.sqlite'))
    sub=parser.add_subparsers(dest='command',required=True)
    sub.add_parser('index').add_argument('paths',nargs='+',type=Path)
    sub.add_parser('ask').add_argument('question')
    args=parser.parse_args()
    model=os.getenv('EMBEDDING_MODEL','text-embedding-3-small')
    corpus=Corpus(args.db,OpenAIEmbeddings(model=model),f'openai:{model}')
    if args.command=='index':
        for path in args.paths: print(corpus.index(path,LocalOCR()))
    else:
        generator=ChatOpenAI(model=os.environ['ANSWER_MODEL'],temperature=0)
        decision=ChatOpenAI(model=os.getenv('DECISION_MODEL',os.environ['ANSWER_MODEL']),temperature=0)
        result=build_graph(corpus,StructuredDecisionModel(decision),generator).invoke({'question':args.question})
        print(result['answer']); print(json.dumps(result['trace']))
