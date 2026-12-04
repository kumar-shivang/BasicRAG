import pytest
pytest.importorskip('langgraph')
pytest.importorskip('langchain_core')
pytest.importorskip('langchain_text_splitters')
from langchain_core.messages import AIMessage
from basicrag.workflow import build_graph, build_tools
from basicrag.providers import Decision, Assessment

class Corpus:
    def catalog(self): return ['report']
    def search(self,q): return [{'id':'a','doc':'report','page':1,'text':'Invoice A'}]
    def semantic(self,q): return [{'id':'b','doc':'report','page':2,'text':'Payment details'}]
    def hybrid(self,q): return self.search(q)+self.semantic(q)
    def read(self,doc,page): return [{'doc':doc,'page':page,'text':'Invoice A'}]

class Decisions:
    def route(self,q,catalog): return Decision(mode='semantic',confidence=1)
    def assess(self,q,evidence): return Assessment(sufficient=True)

class Planner:
    def __init__(self): self.n=0
    def bind_tools(self,tools): return self
    def invoke(self,messages):
        self.n+=1
        if self.n==1:
            return AIMessage(content='',tool_calls=[{'name':n,'args':{'query':'invoice'},'id':str(i)} for i,n in enumerate(['search_bm25','search_dense','search_hybrid'])])
        return AIMessage(content='Done')

class Generator:
    def invoke(self,messages): return AIMessage(content='Invoice A [report, p. 1]')

def test_agent_calls_independent_retrievers():
    result=build_graph(Corpus(),Decisions(),Generator(),agent_model=Planner()).invoke({'question':'Find invoice'})
    assert all(t in result['trace'] for t in ('search_bm25','search_dense','search_hybrid'))
    assert result['sufficient'] and 'Invoice A' in result['answer']
