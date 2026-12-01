# MultiRAG Maintenance & Evaluation Scripts

Standalone CLI scripts for offline document ingestion, BM25 vocabulary fitting, and RAGAS evaluation.

---

## Available Scripts

| Script | Command | Purpose |
| :--- | :--- | :--- |
| **`ingest.py`** | `uv run python scripts/ingest.py` | Scans documents in `DATA_DIR`, applies modality-aware chunking, embeds chunks, and upserts dense + sparse vectors to Pinecone. |
| **`fit_bm25.py`** | `uv run python scripts/fit_bm25.py` | Fits the BM25 vocabulary over all corpus chunks and saves `data/bm25_model.json`. |
| **`evaluate.py`** | `uv run python scripts/evaluate.py` | Runs end-to-end RAGAS evaluation (`Faithfulness`, `Answer Relevancy`, `Context Precision`, `Context Recall`) against a golden dataset. |

---

## 1. Document Ingestion — `scripts/ingest.py`

Coordinates document ingestion from the command line without starting the web server.

### Behavior
- Routes each supported file (`.pdf`, `.txt`, `.docx`, `.json`, `.md`, `.pptx`) through `chunking/router.py`.
- Tracks ingested files via file size, mtime, and SHA-256 hash in `DATA_DIR/.ingested_registry.json` to skip unchanged files.
- Generates 384-dimensional dense vectors using `paraphrase-multilingual-MiniLM-L12-v2` and fits/upserts BM25 sparse vectors to Pinecone Serverless.

### Usage
```bash
# Ingest new or modified files in the default DATA_DIR
uv run python scripts/ingest.py

# Force re-ingestion of all files
uv run python scripts/ingest.py --force

# Ingest from a custom folder
uv run python scripts/ingest.py --dir path/to/my_documents
```

### CLI Arguments
| Argument | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `--dir` | `str` | `.env: DATA_DIR` | Target directory containing documents to ingest |
| `--force` | `flag` | `False` | Bypasses the ingestion registry and re-chunks all files |

---

## 2. BM25 Model Fitting — `scripts/fit_bm25.py`

Fits TF-IDF / BM25 statistics across the document directory and exports the sparse encoder model.

### Usage
```bash
# Fit BM25 on the default DATA_DIR
uv run python scripts/fit_bm25.py

# Fit BM25 on a custom folder
uv run python scripts/fit_bm25.py --dir path/to/my_documents
```

Outputs `data/bm25_model.json` (or `BM25_MODEL_PATH`). Re-run `uv run python scripts/ingest.py --force` afterwards if you want to refresh sparse vectors in Pinecone.

---

## 3. RAGAS Evaluation — `scripts/evaluate.py`

Evaluates retrieval and generation quality against a golden set using RAGAS and either the **`omnirouter`** or **`ollama`** (local Ollama or Ollama Cloud via `OLLAMA_JUDGE_MODEL`) judge.

### Metrics Computed
- **Faithfulness**: Claims in the generated answer supported by the retrieved context.
- **Answer Relevancy**: How directly the generated answer addresses the question.
- **Context Precision**: Signal-to-noise ranking quality of retrieved chunks.
- **Context Recall**: Ground-truth coverage within the retrieved contexts.

### Usage
```bash
# Run with default golden set (data/eval/golden_set_v2.json) and default judge from .env
uv run python scripts/evaluate.py

# Use OmniRouter judge explicitly
uv run python scripts/evaluate.py --judge omnirouter

# Use Ollama / Ollama Cloud judge (uses OLLAMA_JUDGE_MODEL if set)
uv run python scripts/evaluate.py --judge ollama

# Quick 5-question smoke test without saving CSV history
uv run python scripts/evaluate.py --limit 5 --no-save

# Re-run Pinecone retrieval and answer generation without caches
uv run python scripts/evaluate.py --fresh-retrieval --no-cache
```

### CLI Arguments
| Argument | Default | Description |
| :--- | :--- | :--- |
| `--golden` | `data/eval/golden_set_v2.json` | Path to golden set JSON |
| `--judge` | `RAGAS_JUDGE` (`omnirouter`) | LLM judge provider: `omnirouter` or `ollama` |
| `--limit` | `None` | Evaluate only the first `N` entries |
| `--no-save` | `False` | Skip writing `per_question_results.csv` and appending to `results_history.csv` |
| `--no-rerank` | `False` | Skip cross-encoder reranking during evaluation |
| `--no-cache` | `False` | Ignore `retrieval_cache.json` and `rag_answers_cache.json` |
| `--fresh-retrieval` | `False` | Re-run Pinecone + reranker even if cached candidates exist |
| `--rag-delay` | `0.0` | Seconds to sleep between uncached RAG calls |

### Outputs
- `data/eval/per_question_results.csv`: Per-question scores, answers, and contexts for the latest run.
- `data/eval/results_history.csv`: Historical summary rows appended after each saved run.

---

## Recommended End-to-End Workflow

```bash
# Step 1: Place documents inside data/
# Step 2: Ingest documents and build BM25 sparse model
uv run python scripts/ingest.py --force

# Step 3: Optionally verify RAGAS evaluation
uv run python scripts/evaluate.py --judge omnirouter

# Step 4: Start the web application (uses local Ollama qwen3:8b)
uv run python main.py
```
