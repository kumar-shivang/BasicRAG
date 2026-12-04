# BasicRag — v0.3 (offline-first)

An adaptive RAG experiment in Python, LangChain and LangGraph. Keep canonical OCR text and original table data separate from search indexes. Use a bounded tool-calling agent to choose retrieval strategies and a deterministic engine for table arithmetic.

## Setup (RTX 2000 Ada, Linux, 16 GB VRAM)

This version has no cloud inference provider. It uses the official local Ollama `lfm2.5:8b` for both tool planning and answers, Liquid `d1-omni-600M` for decisions, Qwen3-Embedding-0.6B for embeddings, BGE-reranker-v2-m3 for reranking, and Docling/TableFormer with Tesseract OCR. Qwen is only an embedding model, not a chat model. The 600M decision model uses named choices in a single forward pass; no token generation or chat-model fallback. Its confidence threshold (0.75) is an uncalibrated starting point.

### One-time online provisioning

Use Python 3.11 or 3.12, a recent NVIDIA driver, CUDA-enabled PyTorch, Tesseract with English language data, and a recent Ollama supporting LFM native tools. Install Python packages and system dependencies on a connected machine of the same OS/architecture before moving offline. Package resolution has not been validated on this environment. Use a dedicated Ollama instance: BasicRag deliberately unloads its configured LFM model on session exit and before GPU indexing.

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

`prepare` downloads HF snapshots into `models/`, records their revisions in `models/manifest.json`, runs the Docling artifact downloader, and pulls the local Ollama model. d1 custom model code is pinned to revision `82033ff9b8efa395f7c1e1ec43477bee518629f2`; review that code and the model license before executing it. Other HF revisions are resolved and recorded when provisioning. Ollama tags and Docling artifacts are not yet cryptographically pinned. Copy `models/`, the Ollama model store, dependencies and system packages to the air-gapped machine (or prepare there before disconnecting). The ZIP does not include weights, packages, or Ollama itself.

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

Optional: `basicrag --models /path/to/models --db /path/to/corpus.sqlite index report.pdf`. `index --table-device cpu` avoids CUDA extraction; `index --skip-tables` skips table extraction. The previous cloud-embedding index is incompatible; rebuild from source into a new database. The embedding manifest revision is part of the index identity.

### Model residency

| Model | Device | Lifecycle |
|---|---|---|
| d1-omni-600M | CPU, FP32 | Lazy loaded per CLI query; released when process exits |
| Qwen3 embedding | CPU | Lazy loaded only on embedding/search, reused within the process |
| BGE reranker | CPU | Lazy loaded only when reranking |
| Docling/TableFormer | CUDA by default | One disposable child process per PDF, exits after extraction |
| LFM2.5-8B-A1B | Ollama GPU placement | Lazy load on inference; 120-second keep-alive; explicit unload on session exit |

This conservative v0 profile avoids competing CUDA workers. Ollama placement is automatic (verify with `ollama ps` and `nvidia-smi`); full GPU placement is not enforced. The CLI uses a per-user Linux file lock to serialize its own sessions; it cannot coordinate other users or other apps sharing the GPU. It is not a multi-tenant scheduler and does not have dynamic VRAM accounting. CPU retrieval avoids GPU swapping but may be slow; benchmark first. Use `doctor --smoke` for real d1, embedding, reranker and LFM native tool-call checks; this is not an end-to-end PDF or RAG quality test.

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
- Both OCR and table metadata use independent BM25/dense rankings, RRF and an optional cross-encoder reranker (default `BAAI/bge-reranker-v2-m3`).

## Query workflow

```mermaid
flowchart TD
  Q[Question] --> R[Typed decision model]
  R -->|Direct| G[Answer generator]
  R -->|Summary| S[Bounded OCR scan] --> G
  R -->|Retrieval / table / mixed| A[Tool-calling planner]
  A -->|Tool calls| T[Execute tools and record evidence]
  T --> E[Evidence gate]
  A -->|Done| E
  E -->|Insufficient, budget remaining| A
  E -->|Sufficient or budget exhausted| G
```

Routing is a hint, not a tool allowlist. Modes: exact, semantic, multihop, compare, aggregate, summary, direct, tabular, mixed. The planner can switch methods on each iteration. The independent answer model uses collected evidence, not the planner's free-form draft. Table/mixed/aggregate routes require an executed table query; mixed also requires text evidence. CLI bounds: four planner rounds, 12 tool calls, 16k evidence characters and 16k scan characters. The LFM context is set to 16,384 tokens with a 1,024-token generation cap; history has an approximate character budget. These are initial heuristics, not calibrated token limits.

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
- Liquid d1 is the experimental non-generative decision baseline; it is not native Jev. d1 does not produce free-form subqueries; LFM handles tool arguments. Column profiling remains heuristic; d1-based column classification is not yet implemented. Exact substring matching, incremental indexing, ANN and production concurrency are future work.
- Local testing uses synthetic tables and fake providers. No real model downloads, dependency resolution, RTX 2000 Ada benchmark, or air-gapped inference have been verified here. Run full tests with dependencies and validate on actual PDFs before using results for decisions.

## References and evaluation

Adaptive-RAG: https://arxiv.org/abs/2403.14403; MultiHop-RAG: https://arxiv.org/abs/2401.15391; FRAMES: https://arxiv.org/abs/2409.12941; Docling: https://github.com/docling-project/docling; OmniDocBench: https://github.com/opendatalab/OmniDocBench; DuckDB: https://duckdb.org/.

Evaluate table detection recall, numeric cell accuracy, role classification, table recall@k, execution correctness, citation accuracy, abstention and latency. Compare BM25, dense, RRF, reranked RRF and adaptive agent using a fixed query set. Separate extraction failures from retrieval and reasoning failures.

Model references: https://huggingface.co/LiquidAI/d1-omni-600M ; https://ollama.com/library/lfm2.5 ; https://huggingface.co/Qwen/Qwen3-Embedding-0.6B ; https://huggingface.co/BAAI/bge-reranker-v2-m3 ; https://docling-project.github.io/docling/usage/advanced_options/.
