# Interview QA Bot — RAG-Powered Interview Preparation API

A production-ready **Retrieval-Augmented Generation (RAG)** API that answers interview questions using semantic search over a curated knowledge base. Built with FastAPI, ChromaDB, and SentenceTransformers.

![Python](https://img.shields.io/badge/Python-3.11+-blue?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?logo=fastapi&logoColor=white)
![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector_DB-orange)
![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?logo=docker&logoColor=white)

---

## Features

- **Hybrid Search** — Combines vector similarity (cosine) with BM25 keyword search using Reciprocal Rank Fusion (RRF) for superior retrieval accuracy
- **Semantic Embeddings** — Uses `BGE-base-en-v1.5` via SentenceTransformers for high-quality document embeddings
- **Persistent Vector Store** — ChromaDB with on-disk persistence; train once, query instantly on restart
- **Dual LLM Support** — HuggingFace Inference API (cloud) or Ollama (local) for answer generation
- **Chunked Ingestion** — Recursive text splitting for optimal embedding of long answers
- **Confidence Thresholding** — Returns a fallback message when retrieval similarity is below 0.3, preventing hallucinated answers

---

## Architecture

```
┌────────────┐     ┌──────────────────────────────────────────────┐
│   Client   │────▶│              FastAPI Server                  │
└────────────┘     │                                              │
                   │  /train                    /ask              │
                   │    │                        │                │
                   │    ▼                        ▼                │
                   │  Load JSON ──▶ Chunk ──▶ Embed    Query      │
                   │                  │                 │         │
                   │                  ▼                 ▼         │
                   │           ┌────────────┐   Vector Search     │
                   │           │  ChromaDB  │◀──────┤            │
                   │           └────────────┘       │            │
                   │           ┌────────────┐   BM25 Search      │
                   │           │ BM25 Index │◀──────┤            │
                   │           └────────────┘       │            │
                   │                          RRF Fusion          │
                   │                                │            │
                   │                                ▼            │
                   │                        ┌──────────────┐     │
                   │                        │  LLM (HF/    │     │
                   │                        │   Ollama)    │     │
                   │                        └──────────────┘     │
                   └──────────────────────────────────────────────┘
```

---

## Tech Stack

| Component         | Technology                          |
|-------------------|-------------------------------------|
| Framework         | FastAPI + Uvicorn                   |
| Vector Database   | ChromaDB (persistent, cosine)       |
| Embeddings        | SentenceTransformers (BGE-base)     |
| Keyword Search    | BM25Okapi (rank-bm25)              |
| Fusion Algorithm  | Reciprocal Rank Fusion (k=60)       |
| LLM (cloud)      | HuggingFace Inference API           |
| LLM (local)      | Ollama                              |
| Text Splitting    | LangChain RecursiveCharacterSplitter|
| Configuration     | Pydantic Settings + dotenv          |

---

## API Endpoints

| Method | Endpoint  | Description                                      |
|--------|-----------|--------------------------------------------------|
| GET    | `/health` | Health check — returns status and document count  |
| GET    | `/status` | Detailed system info (model, search config, etc.) |
| POST   | `/train`  | Ingest JSON data, chunk, embed, and index         |
| POST   | `/ask`    | Ask an interview question, get a RAG answer       |

Interactive docs available at `/docs` (Swagger UI) when the server is running.

---

## Quick Start

### 1. Clone and install

```bash
git clone https://github.com/surekha-polarapu/RAG-INTERVIEW-bot.git
cd RAG-INTERVIEW-bot
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure environment

```bash
cp .env.example .env
# Edit .env and add your HuggingFace API key
```

### 3. Add interview data

Place your interview data as `chunk_*.json` files in the project root. Each file should be a JSON array of objects with `question`, `answer_preview`, `first_role`, and `company` fields.

### 4. Run the server

```bash
uvicorn main:app --host 0.0.0.0 --port 8000
```

### 5. Train the pipeline

```bash
curl -X POST http://localhost:8000/train
```

### 6. Ask a question

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is a decorator in Python?", "top_k": 5}'
```

---

## Docker

```bash
docker compose up --build
```

See [DOCKER_SETUP.md](DOCKER_SETUP.md) for detailed Docker configuration.

---

## Project Structure

```
├── main.py              # FastAPI application and route definitions
├── rag_pipeline.py      # Core RAG pipeline (embed, search, fuse, generate)
├── utils.py             # Data loading, document creation, text chunking
├── config.py            # Pydantic settings (loads from .env)
├── schemas.py           # Request/response Pydantic models
├── requirements.txt     # Python dependencies
├── .env.example         # Environment template (copy to .env)
├── Dockerfile           # Multi-stage Docker build
└── docker-compose.yml   # Docker Compose configuration
```

---

## How It Works

1. **Training (`POST /train`)** — Loads interview Q&A records from JSON files, creates structured documents (question + role + company + answer), splits long answers into overlapping chunks, embeds all chunks using BGE, and stores them in ChromaDB. A BM25 index is also built for keyword search.

2. **Querying (`POST /ask`)** — Embeds the user's question, runs both vector similarity search and BM25 keyword search, combines results using Reciprocal Rank Fusion (RRF), checks if the best match exceeds the similarity threshold (0.3), then sends the top retrieved chunks as context to an LLM to generate a grounded answer.

---

## License

This project is open source and available under the [MIT License](LICENSE).
