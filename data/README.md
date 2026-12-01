# Data Directory & Document Storage

Persistent local storage for MultiRAG documents, BM25 sparse weights, ingestion state, and local evaluation artifacts. Except for this README, contents of `data/` are excluded from Git via `.gitignore`.

---

## Directory Layout

```text
data/
├── README.md                  # Tracked documentation
├── .ingested_registry.json    # Size, mtime, and SHA-256 deduplication registry
├── bm25_model.json            # Fitted BM25 vocabulary weights for sparse hybrid search
└── eval/                      # Golden sets, caches, and RAGAS CSV evaluation outputs
```

---

## Supported Document Formats

MultiRAG routes each supported format through [`chunking/router.py`](../chunking/router.py):

| Extension | Format | Loader | Chunking Strategy |
| :--- | :--- | :--- | :--- |
| **`.pdf`** | PDF | `PyPDFLoader` | Granular `380`-char chunks (`>12` pages) or recursive `1,000`-char chunks (`<=12` pages) |
| **`.docx`** | Word | `Docx2txtLoader` (`python-docx` fallback) | Granular `380`-char chunks (`>1,000` chars) or recursive `1,000`-char chunks |
| **`.pptx`** | PowerPoint | `python-pptx` | Slide-Node chunking (title, body text, and table rows per slide) |
| **`.md`** | Markdown | `TextLoader` | Header-Ancestor outline prefixes (`H1 > H2 > H3`) split into `380`-char chunks |
| **`.txt`** | Plain Text | `TextLoader` | Granular `380`-char chunks (`>1,200` chars) or recursive `1,000`-char chunks |
| **`.json`** | JSON | Native `json` parser | Schema-Aware chunking per record/object |

> **Note:** PDFs require a selectable text layer; image-only PDFs must be OCR'd prior to ingestion.

---

## How Ingestion Works

1. **Web Upload or CLI Batch Ingestion**: Files uploaded via `/upload` or placed in `data/` and processed with `scripts/ingest.py` are chunked, embedded with `paraphrase-multilingual-MiniLM-L12-v2`, and indexed into Pinecone Serverless.
2. **Deduplication**: `data/.ingested_registry.json` tracks file fingerprints so unchanged documents are skipped unless `--force` is passed.
3. **BM25 Sparse Indexing**: Batch ingestion fits `data/bm25_model.json` across the corpus and upserts sparse keyword vectors alongside dense embeddings for hybrid retrieval (`alpha = 0.75`).

---

## Manual CLI Commands

```bash
# Ingest new or updated documents in data/
uv run python scripts/ingest.py

# Force re-ingestion of all documents
uv run python scripts/ingest.py --force

# Re-fit the BM25 sparse model standalone
uv run python scripts/fit_bm25.py
```
