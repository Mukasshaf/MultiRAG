# MultiRAG v2: Multilingual Document Intelligence

A production ready local RAG (Retrieval Augmented Generation) platform designed for multilingual document question-answering.

MultiRAG combines hybrid search (dense embeddings + BM25 sparse keyword matching), cross-encoder reranking, modality-aware document chunking, and conversational memory with query condensation, streaming answers locally via Ollama (`qwen3:8b`).

---

## Key Features

* **Hybrid Search (Dense + Sparse)**: Combines semantic vector similarity (`paraphrase-multilingual-MiniLM-L12-v2`, 384 dimensions) with keyword-exact BM25 sparse matching in Pinecone Serverless using tunable convex alpha blending (`alpha = 0.75`):

  `Score = α · DenseScore + (1 - α) · SparseScore`

* **Two-Stage Retrieval with Cross-Encoder**: Queries retrieve top `35` hybrid candidates (`RERANKER_CANDIDATES=35`), rerank with `BAAI/bge-reranker-v2-m3`, select top `12` (`TOP_K_RESULTS=12`), and pack deduplicated chunks in rank order up to an 8,000-character context budget.
* **Modality-Aware Multi-Strategy Chunking**: Routes each file type through [`chunking/router.py`](chunking/router.py):
  * **Granular Chunking (`380` chars, `50` overlap)**: Used for textbook PDFs (`>12` pages), longer Word documents (`>1,000` chars), and longer plain-text files (`>1,200` chars) for direct chunk retrieval without parent-hydration overhead.
  * **Header-Ancestor**: Markdown files preserve structural outline hierarchy (`H1 > H2 > H3`) prefixed onto `380`-character chunks.
  * **Slide-Node**: PPTX decks are chunked per slide with slide titles, body text, and table rows.
  * **Schema-Aware**: JSON files are serialized cleanly per record/object.
  * **Recursive Splitting**: Shorter PDFs (`<=12` pages), DOCX (`<=1,000` chars), and TXT (`<=1,200` chars) use `RecursiveCharacterTextSplitter` (`1,000` chars, `150` overlap).
* **Conversational Memory & Query Condensation**: Multi-turn chat sessions maintain a rolling 5 turn window and rewrite follow up questions into standalone queries in the user's original language via local Ollama.
* **Multilingual Support**: Chunk-level language detection (`langdetect`) and multilingual embeddings support queries across languages (tested on English and Japanese).
* **Real-Time Streaming UI**: FastAPI SSE endpoint streaming tokens from Ollama into a web interface.

---

## Architecture

<p align="center">
  <img src="assets/MultiRAG_Architecture.png" alt="MultiRAG 2.0 System Architecture" width="100%" />
</p>

---

## Technology Stack

| Layer | Component | Description |
| :--- | :--- | :--- |
| **Backend & API** | **FastAPI** | Async REST API with Server-Sent Events (SSE) streaming |
| **Vector Database** | **Pinecone Serverless** | Hybrid index storing dense vectors (384-d) + sparse BM25 indices |
| **Local LLM** | **Ollama** | Local LLM inference (`qwen3:8b` default via `OLLAMA_MODEL`) |
| **Dense Embeddings** | **Sentence-Transformers** | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (384-d) |
| **Sparse Embeddings** | **Pinecone Text (BM25)** | Corpus-fitted statistical keyword frequency encoder |
| **Reranker** | **BAAI Cross-Encoder** | `BAAI/bge-reranker-v2-m3` for cross-attention reranking |
| **Evaluation** | **RAGAS** | Automated evaluation with `omnirouter` or `ollama` (including Ollama Cloud) judges |

---

## Evaluation Benchmarks (40 Questions)

All context-packing variants were evaluated in a 4-arm ablation under a pinned `omnirouter` judge (`antigravity/gemini-3.8-flash-high`). Direct child-chunk retrieval (`off`, now the sole pipeline) tied parent hydration on Context Recall across common questions (`0.6856`) with the highest Faithfulness (`0.9687`), while avoiding hydration complexity and the precision drop caused by split packaging (`-0.1481` CP).

| Benchmark | Metric | Score |
| :--- | :--- | :---: |
| **Retrieval Pool**| Hit-Rate @ 1 | 82.50% |
| **Retrieval Pool** | Hit-Rate @ 5 | 95.00% |
| **Retrieval Pool** | Hit-Rate @ 12 | 97.50% |
| **Retrieval Pool** | Mean Reciprocal Rank (MRR) | 0.8799 |
| **RAGAS** | Faithfulness | 0.9551 |
| **RAGAS** | Answer Relevancy | 0.9332 |
| **RAGAS** | Context Precision | 0.8809 |
| **RAGAS** | Context Recall | 0.8176 |

---

## Quick Start Guide

### 1. Setup Environment

Requires Python 3.10+, [uv](https://github.com/astral-sh/uv), and [Ollama](https://ollama.com).

```bash
git clone https://github.com/Mukasshaf/MultiRAG.git
cd MultiRAG
uv sync
```

### 2. Configure Credentials

Copy `.env.example` to `.env` and fill in your Pinecone key and optional evaluation judge settings:

```bash
# Windows PowerShell
Copy-Item .env.example .env

# Linux / macOS
cp .env.example .env
```

### 3. Run Application

Start Ollama, pull the default local model (`qwen3:8b`), and launch FastAPI:

```bash
ollama serve
ollama pull qwen3:8b
uv run python main.py
```

Access the UI at `http://localhost:8000` and interactive API docs at `http://localhost:8000/docs`.

---

## Batch Ingestion & Evaluation

For CLI document ingestion, BM25 fitting, and RAGAS evaluation commands, see [scripts/README.md](scripts/README.md) and [data/README.md](data/README.md).

---

## REST API Reference

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Web application interface |
| `GET` | `/health` | Live health probe checking Ollama and Pinecone connections |
| `POST` | `/chat` | SSE endpoint streaming generated tokens (`query`, `session_id`, optional `top_k` / `filters`) |
| `POST` | `/chat/full` | Non-streaming endpoint returning full JSON response and retrieved contexts |
| `POST` | `/upload` | Multipart file upload; ingests supported files into Pinecone |
| `GET` | `/documents` | Lists ingested documents, chunk counts, and timestamps |
| `DELETE` | `/documents/{filename}` | Deletes document vectors from Pinecone and removes local file |
| `GET` | `/index/stats` | Returns Pinecone index statistics |
| `GET` | `/sessions/{session_id}` | Retrieves multi-turn conversation history |

---

## License

MIT License. Free for personal, academic and commercial use.
