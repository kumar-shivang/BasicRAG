"""Real model smoke checks; run with network egress disabled after provisioning."""
from .offline import generation_session

def smoke(root):
    from .local_models import LocalEmbedder, LocalReranker
    from .decision import D1DecisionModel
    from langchain_core.tools import tool
    import math
    @tool
    def lookup_invoice(invoice_id: str) -> str:
        """Look up an invoice by ID."""
        return 'Invoice '+invoice_id
    d=D1DecisionModel(root/'decision')
    route=d.route('What is the invoice number in the report?', ['report.pdf'])
    print('d1 route:',route.mode,route.confidence)
    print('d1 coverage:',d.assess('What is the invoice number?', 'The invoice number is A17.'))
    emb=LocalEmbedder(root/'embedding'); a=emb.embed_documents(['Invoice A17','Weather report']); b=emb.embed_query('invoice number')
    if len(a)!=2 or not b or any(len(v)!=len(b) or not all(map(math.isfinite,v)) for v in [*a,b]): raise RuntimeError('Embedding smoke failed')
    scores=LocalReranker(root/'reranker').score('invoice number',['Invoice A17','Weather report'])
    if len(scores)!=2 or not all(map(math.isfinite,scores)): raise RuntimeError('Reranker smoke failed')
    with generation_session() as model:
        response=model.bind_tools([lookup_invoice]).invoke('Call lookup_invoice with invoice_id A17. Do not answer in prose.')
        if not any(c['name']=='lookup_invoice' and c['args'].get('invoice_id')=='A17' for c in response.tool_calls):
            raise RuntimeError('Native LFM tool calling smoke failed; check Ollama version and model template')
        print('LFM tool call:', response.tool_calls)
    print('Local model smoke passed. PDF extraction and full graph tests still required.')
