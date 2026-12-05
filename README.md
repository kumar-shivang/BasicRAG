# BasicRag — v0.4 (offline-first)

An adaptive RAG experiment in Python, LangChain and LangGraph. Keep canonical OCR text and original table data separate from search indexes. Use a bounded tool-calling agent to choose retrieval strategies and a deterministic engine for table arithmetic.

## Setup (RTX 2000 Ada, Linux, 16 GB VRAM)

This version has no cloud inference provider. It uses the official local Ollama `lfm3:1.7b` for both tool planning and answers, Liquid `d1-2B` for decisions, Qwen3-Embedding-0.6B for embeddings, BGE-reranker-v2-m3 for reranking, Docling/TableFormer with Tesseract OCR, and `lfm3-vl:2b` for image captioning. Qwen is only an embedding model, not a chat model. The 2B decision model uses named choices in a single forward pass; no token generation or chat-model fallback. Its confidence threshold (0.75) is an uncalibrated starting point.

### One-time online provisioning

Use Python 3.11 or 3.12, a recent NVIDIA driver, CUDA-enabled PyTorch, Tesseract with English language data, and a recent Ollama supporting LFM native tools. Install Python packages and system dependencies on a connected machine of the same OS/architecture before moving offline. Package resolution has not been validated on this environment. Use a dedicated Ollama instance: BasicRag unloads its configured LFM models on session exit or during OOM recovery. Do not share this Ollama service with other workloads.

```sh
python -m venv .venv
source .venv/bin/activate
pip install -e '.[offline,test]'
# If using a separate Ollama service, set OLLAMA_NO_CLOUD=1 in its environment.
# On a machine without an existing service, run in another terminal:
OLLAMA_NO_CLOUD=1 OLLAMA_HOST=127.0.0.1:11434 ollama serve
# Explicit online provisioning:
basicrag prepare
```

`prepare` downloads HF snapshots into `models/`, records their revisions in `models/manifest.json`, runs the Docling artifact downloader, and pulls both local Ollama models. d1 custom model code is pinned to revision `cfe5760ff5d5998f91d9ac56bd4b2dbd96996d41`; review that code and the model license before executing it. The offline extra pins Transformers 5.22.2 for compatibility with this revision. Other HF revisions are resolved and recorded when provisioning. Ollama tags and Docling artifacts are not yet cryptographically pinned. Copy `models/`, the Ollama model store, dependencies and system packages to the air-gapped machine (or prepare there before disconnecting). The ZIP does not include weights, packages, or Ollama itself.

### Offline use

Disable outbound network access at the OS/firewall level while preserving loopback. The app sets HF/Transformers offline flags, disables LangSmith tracing, uses local artifact paths and a fixed loopback-only Ollama endpoint, and has no cloud fallback. These settings are not an OS network sandbox. The Ollama server must separately be configured with `OLLAMA_NO_CLOUD=1`.

```sh
basicrag doctor --offline
basicrag doctor --offline --smoke
basicrag index report.pdf notes.md
basicrag ask 'Which region had the highest revenue in 2025?'
basicrag ask 'Why did revenue fall despite higher sales?'
pytest -q
```

Optional: `basicrag --models /path/to/models --db /path/to/corpus.sqlite index report.pdf`. `index --table-device cpu` avoids CUDA extraction; `index --skip-tables` skips table extraction, and `index --skip-captions` skips image captioning. `ask --decision-device cpu` moves the decision model to CPU. If upgrading v0.3, use a fresh `--models` directory to avoid mixing old and new decision files, and reindex the PDFs to include captions. If embedding revisions change, use a fresh database. The previous cloud-embedding index is incompatible; rebuild from source into a new database. The embedding manifest revision is part of the index identity.

### Model residency

| Model | Device | Lifecycle |
|---|---|---|
| d1-2B | GPU BF16 (CPU FP32 optional) | Lazy load, evict on OOM, released at process exit |
| Qwen3 embedding | CPU by default, CUDA with `basicrag --embedding-device cuda index …` or `basicrag --embedding-device cuda ask …` | Lazy loaded on embedding/search. On CUDA it can be evicted on OOM and reloaded on demand. |
| BGE reranker | CPU by default, CUDA with `basicrag --rerank-device cuda ask …` | Lazy loaded on reranking. On CUDA it can be evicted on OOM and reloaded on demand. |
| Docling/TableFormer | CUDA by default | One disposable child process per PDF, exits after extraction |
| LFM3-1.7B | Ollama GPU placement | Lazy load on inference; 120-second keep-alive; explicit unload on session exit |
| LFM3-VL-2B | Ollama GPU placement | Lazy load on first figure; 120-second keep-alive; unload after indexing |

A minimal serial residency manager wraps LFM generation/tool calls, VLM captions, d1 GPU decisions, and Docling subprocess extraction. When a recognized OOM occurs, evict exactly one least-recently-used **idle** registered model, then retry the failed operation once. No idle victim, failed eviction, or a second OOM is a hard failure. Unknown errors are propagated. Docling releases its allocations by exiting its child process; d1 releases its model reference and CUDA cache; Ollama receives `keep_alive=0`. Ollama placement is automatic (verify with `ollama ps` and `nvidia-smi`); it may itself choose CPU offload before any OOM reaches BasicRag. CPU retrieval models are not GPU eviction candidates. The per-user Linux lock serializes BasicRag sessions only; use a dedicated Ollama server. No dynamic VRAM budget, cross-process scheduling, concurrency, or external model eviction. Use `doctor --smoke` for real d1, embeddings, reranker, LFM native tools and VLM caption checks; this is not an end-to-end PDF or RAG quality test.

## Indexing

```mermaid
flowchart TD
  PDF --> OCR --> Pages --> Chunker --> BM25
  Docling --> Figures --> VLM --> Pages
  Chunker --> Embeddings --> Dense
  PDF --> Docling --> RawJSON --> Profile --> Catalog
  Profile --> CSV
  Catalog --> TableBM25
  Catalog --> TableDense
```

- Generic OCR interface; native PDF text extraction + Tesseract fallback; LangChain recursive splitter and generic LangChain Embeddings interface.
- Docling extracts picture regions in the same PDF pass as tables. Crops are rendered at 2x scale, then captioned by the local LFM3-VL model after the Docling subprocess exits. Each generated caption is appended to its original OCR page within `<IMAGE-CAPTION>` and `</IMAGE-CAPTION>` tags, with page and figure numbers; ordinary LangChain chunking then indexes it in both BM25 and dense retrieval. Standalone images are also captioned. Captions are not verified measurements; do not use them for numerical computation. Crops are temporary; exact reading-order placement, figure coverage validation and visual re-reading are not implemented.
- SQLite stores OCR pages, chunks, FTS5/BM25, vectors and table metadata. The small-corpus dense baseline uses exhaustive cosine search.
- Docling ACCURATE mode extracts tables directly from PDFs. Each table receives a stable content-derived ID and a folder containing `raw.json` (including original Docling provenance), `metadata.json`, and `table.csv`. The table index is invalidated before reindexing; a failure leaves the document's tables marked pending/failed, not silently stale. Old unreferenced table folders are not garbage-collected.
- The conservative profiler recognizes measures, dimensions, identifiers, temporal columns and unknown numeric columns. Unknown semantics are not guessed. `has_quantitative_data` is a discovery hint, not a guarantee of correct OCR or correct measurement classification.
- Both OCR and table metadata use independent BM25/dense rankings, RRF and an optional cross-encoder reranker (default `BAAI/bge-reranker-v2-m3`).

## Query workflow

```mermaid
flowchart TD
  Q[Question] --> R[Typed route]
  R -->|Direct| G[Answer generator]
  R -->|Summary| S[Bounded OCR scan] --> G
  R -->|Retrieval / table / mixed| P[Create todo list]
  P --> A[Tool-calling planner]
  A --> T[Execute tools and update todos]
  T -->|Large result| F[Result file]
  F -->|Read selected lines| A
  T -->|Pending work and remaining budget| A
  T -->|Todo list resolved or budget exhausted| G
```

Routing suggests a retrieval strategy. The planner creates todos with focused queries. BasicRAG runs a first search for the question and its subtopics, including scoped searches when the question names documents. The planner can use more tools to fill the remaining gaps. Searches and page reads accept unambiguous filenames. The answer model cites evidence markers that BasicRAG resolves to the actual PDF and page. Numerical table claims use executed table results.

Tool outputs over 4,000 characters are written to a temporary directory for the current query. The planner receives a file ID and can read selected lines with `read_result`. Explicit reads take priority when fitting evidence into the answer context. The directory is removed when the query ends. The CLI allows one initial planning round, four further planning rounds, 12 retrieval or file-read calls, 16,000 evidence characters, and 16,000 scan characters. Ollama uses a 16,384-token context and a 1,024-token generation cap.

| Tool | Behavior |
|---|---|
| write_todos | create or update the plan with pending, completed, and blocked items |
| read_result | page through a saved result using its query-local file ID |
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
- Table computations are scoped to one table and may have limited corpus coverage. Summary uses one bounded scan. Todo completion is the planner's assessment, and citation and answer verification are still manual.
- Liquid d1 is the experimental non-generative decision baseline; it is not native Jev. d1 does not produce free-form subqueries; LFM handles tool arguments. Column profiling remains heuristic; d1-based column classification is not yet implemented. Exact substring matching, incremental indexing, ANN and production concurrency are future work.
- Local testing uses synthetic tables and fake providers. No real model downloads, dependency resolution, RTX 2000 Ada benchmark, real picture extraction/caption quality, or air-gapped inference have been verified here. OOM recovery is unit-tested with simulated errors, not actual CUDA pressure. The basic chunker may split long caption tags across chunks. Run full tests with dependencies and validate on actual PDFs before using results for decisions.

## References and evaluation

Adaptive-RAG: https://arxiv.org/abs/2403.14403; MultiHop-RAG: https://arxiv.org/abs/2401.15391; FRAMES: https://arxiv.org/abs/2409.12941; Docling: https://github.com/docling-project/docling; OmniDocBench: https://github.com/opendatalab/OmniDocBench; DuckDB: https://duckdb.org/.

Evaluate table detection recall, numeric cell accuracy, role classification, table recall@k, execution correctness, citation accuracy, abstention and latency. Compare BM25, dense, RRF, reranked RRF and adaptive agent using a fixed query set. Separate extraction failures from retrieval and reasoning failures.

Model references: https://huggingface.co/LiquidAI/d1-2B ; https://ollama.com/library/lfm3 ; https://ollama.com/library/lfm3-vl ; https://huggingface.co/Qwen/Qwen3-Embedding-0.6B ; https://huggingface.co/BAAI/bge-reranker-v2-m3 ; https://docling-project.github.io/docling/usage/advanced_options/.
