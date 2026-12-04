# BasicRag — v0.2

An adaptive RAG experiment in Python, LangChain and LangGraph. Keep canonical OCR text and original table data separate from search indexes. Use a bounded tool-calling agent to choose retrieval strategies and a deterministic engine for table arithmetic.

## Setup

Python 3.11+; a Python 3.11 or 3.12 virtual environment is recommended for ML dependencies. Install Tesseract separately if using scanned PDFs or images. First Docling/cross-encoder runs may download model weights.

```sh
pip install -e '.[ocr,tables,rerank,test]'
export OPENAI_API_KEY=...
export ANSWER_MODEL=...  # tool/structured-output compatible model
# Optional: DECISION_MODEL, AGENT_MODEL, EMBEDDING_MODEL, RERANKER_MODEL
basicrag index report.pdf notes.md
basicrag ask 'Which region had the highest revenue in 2025?'
basicrag ask 'Why did revenue fall despite higher sales?'
pytest -q
```

For a lightweight text-only run, omit the tables/rerank extras and use `basicrag --reranker none index --skip-tables report.pdf` and `basicrag --reranker none ask '...'`. The default CLI sends text and table data to configured OpenAI models. Do not index confidential data without approval; local adapters can implement the provider interfaces.

## Indexing

```mermaid
flowchart TD
  PDF --> OCR --> Pages --> Chunker --> BM25
  Chunker --> Embeddings --> Dense
  PDF --> Docling --> RawJSON --> Profile --> Catalog
  Profile --> CSV
  Catalog --> TableBM25
  Catalog --> TableDense
```

- Generic OCR interface; native PDF text extraction + Tesseract fallback; LangChain recursive splitter and generic LangChain Embeddings interface.
- SQLite stores OCR pages, chunks, FTS5/BM25, vectors and table metadata. The small-corpus dense baseline uses exhaustive cosine search.
- Docling ACCURATE mode extracts tables directly from PDFs. Each table receives a stable content-derived ID and a folder containing `raw.json` (including original Docling provenance), `metadata.json`, and `table.csv`. The table index is invalidated before reindexing; a failure leaves the document's tables marked pending/failed, not silently stale. Old unreferenced table folders are not garbage-collected.
- The conservative profiler recognizes measures, dimensions, identifiers, temporal columns and unknown numeric columns. Unknown semantics are not guessed. `has_quantitative_data` is a discovery hint, not a guarantee of correct OCR or correct measurement classification.
- Both OCR and table metadata use independent BM25/dense rankings, RRF and an optional cross-encoder reranker (default `cross-encoder/ms-marco-MiniLM-L6-v2`).

## Query workflow

```mermaid
flowchart TD
  Q[Question] --> R[Typed decision model]
  R -->|Direct| G[Answer generator]
  R -->|Summary| S[Bounded OCR scan] --> G
  R -->|Retrieval / table / mixed| A[Tool-calling planner]
  A -->|Tool calls| T[Execute tools and record evidence]
  T -->|Budget remaining| A
  T -->|Budget exhausted| E[Evidence gate]
  A -->|Done| E
  E -->|Insufficient, budget remaining| A
  E -->|Sufficient or budget exhausted| G
```

Routing is a hint, not a tool allowlist. Modes: exact, semantic, multihop, compare, aggregate, summary, direct, tabular, mixed. The planner can switch methods on each iteration. The independent answer model uses collected evidence, not the planner's free-form draft. Table/mixed/aggregate routes require an executed table query; mixed also requires text evidence. Default bounds: six planner rounds, 24 tool calls, 100k evidence characters; full scans are limited to 100k characters. These are initial heuristics, not calibrated token limits.

| Tool | Behavior |
|---|---|
| search_bm25 | independent lexical retrieval |
| search_dense | independent semantic retrieval |
| search_hybrid | BM25 + dense + RRF + optional reranking |
| read_page / list_documents | canonical OCR and document discovery |
| search_tables | discover tables; choose bm25/dense/hybrid and optionally filter quantitative tables |
| describe_table / preview_table | schema, roles, units, warnings, and sample rows |
| query_table | compile typed plan into parameterized SQL; execute via DuckDB |
| table_index_status | check per-document table indexing coverage |

The table query plan supports select, count, sum, avg, min, max, filters and group by on one table. SQL identifiers are checked against the catalog; filter values are parameters; no arbitrary SQL or file paths are exposed to the model. DuckDB external access is disabled during execution. Numeric values are parsed into fixed-precision decimals where possible. AVG may be approximate. Aggregation is blocked for tables with potential total rows, missing measure values, unknown measures or inappropriate SUM columns. Every result carries source pages, extraction warnings, operation and scope. Extraction is **heuristic-only**; the final answer must disclose that it was not verified against PDF pixels.

## Known limitations

- No claim of complete table detection or accurate numerical OCR; no real PDF benchmark run. No pixel-level reconciliation, multi-page stitching, extractor fallback, semantic-role classifier, unit conversion, cross-table joins, or typed Parquet export yet. CSV/JSON are retained; typed DuckDB tables are constructed on demand.
- Whole-corpus counts and multi-table exhaustive computations are not guaranteed; each execution is explicitly scoped to one table. Summary uses one bounded scan rather than map-reduce. No deterministic citation/answer verification yet; the evidence model is only a gate, not proof of correctness.
- Generic structured-output chat model is the decision baseline, not native Jev. Exact substring matching, incremental indexing, ANN and production concurrency are future work.
- Local testing uses synthetic tables and fake providers. Run full tests with dependencies and validate on actual PDFs before using results for decisions.

## References and evaluation

Adaptive-RAG: https://arxiv.org/abs/2403.14403; MultiHop-RAG: https://arxiv.org/abs/2401.15391; FRAMES: https://arxiv.org/abs/2409.12941; Docling: https://github.com/docling-project/docling; OmniDocBench: https://github.com/opendatalab/OmniDocBench; DuckDB: https://duckdb.org/.

Evaluate table detection recall, numeric cell accuracy, role classification, table recall@k, execution correctness, citation accuracy, abstention and latency. Compare BM25, dense, RRF, reranked RRF and adaptive agent using a fixed query set. Separate extraction failures from retrieval and reasoning failures.
