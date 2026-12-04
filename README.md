# BasicRag

A small Python/LangChain/LangGraph adaptive document retrieval framework. OCR pages are canonical, and both lexical and vector indexes derive from them.

## Run

Python 3.11+. `pip install -e '.[ocr,test]'`. Install the Tesseract binary for scanned PDFs and images. Set `OPENAI_API_KEY`, `ANSWER_MODEL` and optionally `DECISION_MODEL` and `EMBEDDING_MODEL`. The default CLI sends text to OpenAI; use local provider adapters for private data.

```sh
basicrag index report.pdf notes.md
basicrag ask 'What is the refund policy?'
pytest
```

## Structure

- `providers.py`: abstract OCR, LangChain Embeddings interface, typed decision protocol. Local OCR implementation uses native PDF extraction when available and Tesseract otherwise. The structured-output chat adapter is a baseline, not a native Jev integration.
- `store.py`: SQLite canonical pages, FTS5/BM25 and exact cosine vector search, reciprocal rank fusion, atomic per-document replacement. Intended for small corpora.
- `workflow.py`: LangGraph routing, bounded corrective retrieval, evidence sufficiency, scan and answer nodes, LangChain file-search/read/RAG tools. The graph invokes selected tools deterministically.
- `cli.py`: example configuration and indexing/query commands.

## Research and routing

Adaptive-RAG (https://arxiv.org/abs/2403.14403) motivates routing based on complexity. MultiHop-RAG (https://arxiv.org/abs/2401.15391) and FRAMES (https://arxiv.org/abs/2409.12941) motivate decomposition and evidence coverage. LangGraph example: https://langchain-ai.github.io/langgraph/tutorials/rag/langgraph_adaptive_rag/. Jev-style typed decisions: https://www.lyzr.ai/blog/jev-as-an-ai-router-and-controller/.

| Mode | Strategy | Status |
|---|---|---|
| exact | lexical search, hybrid fallback | baseline |
| semantic | reciprocal rank fusion | baseline |
| multihop | subqueries, assess, retry | baseline |
| compare | separate subqueries, evidence assessment | baseline |
| summary | bounded full OCR scan, one synthesis | baseline; map-reduce not implemented |
| aggregate | scan entire scope | extraction and deterministic calculation not implemented; refuses numeric result |
| direct | greetings/capabilities | baseline |

## Limitations / next steps

This is a starter, not production-ready. Full-text search is token-based rather than exact substring matching. OCR layout/table structure is not preserved. Add exact literal search and line ranges, parent context expansion, typed record extraction with provenance and deterministic aggregation, map-reduce summaries, scoped retrieval, native Jev integration, calibrated router evaluation, citation validation, token budgets, reranking, concurrency, deletion and scalable ANN storage. The confidence threshold is an uncalibrated initial heuristic. Model grading is not proof of grounding. No claim of benchmark improvement is made.

Evaluate routing accuracy, evidence recall, citation accuracy, answer correctness, abstention, latency and cost separately for each query type, with a fixed hybrid RAG baseline. Include unanswerable, ambiguous, mixed-intent and OCR-error cases.
