# Docker Setup Guide - Interview QA Chatbot

## Overview

The Interview QA Chatbot is a RAG (Retrieval-Augmented Generation) application built with FastAPI. It ingests interview Q&A data, stores embeddings in ChromaDB, and uses an LLM (HuggingFace Inference API or local Ollama) to answer interview questions.

This guide covers how to build, run, and manage the application using Docker.

---

## Prerequisites

| Requirement | Version |
|---|---|
| Docker | 20.10+ |
| Docker Compose | v2.0+ |
| HuggingFace API Key | Free at https://huggingface.co/settings/tokens |

---

## Project Structure

```
.
├── app/                     # FastAPI application package
│   ├── __init__.py
│   ├── main.py              # App factory, lifespan, middleware, routers
│   ├── config.py            # Pydantic-settings configuration
│   ├── dependencies.py      # Shared RAG pipeline dependency injection
│   ├── models/
│   │   └── schemas.py       # Pydantic request/response models
│   ├── routers/
│   │   ├── health.py        # GET /health
│   │   ├── training.py      # POST /train
│   │   ├── chat.py          # POST /ask
│   │   └── topics.py        # GET /topics, GET /roles/{role}/questions
│   ├── services/
│   │   ├── rag_pipeline.py  # RAG pipeline (embedding, retrieval, LLM)
│   │   └── utils.py         # Data loading and text chunking
│   ├── templates/           # Jinja2 HTML templates (chat UI)
│   └── static/              # CSS stylesheets
├── chunk_*.json             # Interview Q&A data (~31 MB)
├── requirements.txt         # Python dependencies
├── Dockerfile               # Multi-stage Docker build
├── docker-compose.yml       # Compose orchestration
├── .dockerignore            # Files excluded from Docker context
└── .env                     # Environment variables (not committed)
```

---

## Quick Start

**1. Create your `.env` file** (if you don't already have one):

```env
HF_API_KEY=hf_your_token_here
HF_MODEL_ID=Qwen/Qwen2.5-Coder-32B-Instruct
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
CHROMA_PERSIST_DIR=./vector_db
DATA_DIR=./
CHUNK_SIZE=500
CHUNK_OVERLAP=50
TOP_K=5
USE_OLLAMA=false
OLLAMA_MODEL=mistral
OLLAMA_URL=http://localhost:11434
```

> Replace `hf_your_token_here` with your actual HuggingFace API key.

**2. Build and start the container:**

```bash
docker compose up --build -d
```

**3. Open the app:**

Visit [http://localhost:8000](http://localhost:8000) in your browser.

Interactive API docs (Swagger UI) are available at [http://localhost:8000/docs](http://localhost:8000/docs).

**4. Train the model:**

Click the **Train** button in the UI, or call the endpoint directly:

```bash
curl -X POST http://localhost:8000/train
```

Training takes 1-2 minutes. Once complete, you can start asking interview questions.

---

## Manual Docker Commands

### Build the image

```bash
docker build -t interview-chatbot .
```

### Run the container

```bash
docker run -d \
  --name interview-qa-bot \
  -p 8000:8000 \
  --env-file .env \
  -v ./vector_db:/app/vector_db \
  interview-chatbot
```

### View logs

```bash
docker logs -f interview-qa-bot
```

### Stop and remove

```bash
docker stop interview-qa-bot
docker rm interview-qa-bot
```

---

## Environment Variables

| Variable | Description | Default |
|---|---|---|
| `HF_API_KEY` | HuggingFace API token for LLM inference | `hf_your_token_here` |
| `HF_MODEL_ID` | HuggingFace model ID for text generation | `mistralai/Mistral-7B-Instruct-v0.3` |
| `EMBEDDING_MODEL` | Sentence-transformer model for embeddings | `sentence-transformers/all-MiniLM-L6-v2` |
| `CHROMA_PERSIST_DIR` | Path to ChromaDB storage directory | `./vector_db` |
| `DATA_DIR` | Directory containing `chunk_*.json` data files | `./` |
| `CHUNK_SIZE` | Text chunk size for splitting documents | `500` |
| `CHUNK_OVERLAP` | Overlap between consecutive chunks | `50` |
| `TOP_K` | Number of similar chunks to retrieve per query | `5` |
| `USE_OLLAMA` | Use local Ollama instead of HuggingFace API | `false` |
| `OLLAMA_MODEL` | Ollama model name (if `USE_OLLAMA=true`) | `mistral` |
| `OLLAMA_URL` | Ollama server URL (if `USE_OLLAMA=true`) | `http://localhost:11434` |

---

## Volumes & Persistence

The `vector_db/` directory is mounted as a Docker volume. This means:

- Trained embeddings **persist** across container restarts
- You only need to run `/train` once — data survives `docker compose down` and `docker compose up`
- To **reset** the vector database, delete the `vector_db/` folder on your host and retrain

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Chat UI frontend |
| `GET` | `/health` | Health check (training status, document count) |
| `GET` | `/topics` | List all topics with question/company counts |
| `GET` | `/roles/{role}/questions` | Top interview questions for a role |
| `POST` | `/train` | Load data, embed, and store in ChromaDB |
| `POST` | `/ask` | Ask an interview question (requires training) |

---

## Troubleshooting

### Port 8000 already in use

Change the host port in `docker-compose.yml`:

```yaml
ports:
  - "9000:8000"   # access at localhost:9000 instead
```

### Container exits immediately

Check logs for errors:

```bash
docker logs interview-qa-bot
```

Common causes:
- Missing or invalid `HF_API_KEY` in `.env`
- `.env` file not in the same directory as `docker-compose.yml`

### Training is slow

Training ~35K records takes 1-2 minutes. The embedding model (~80 MB) is downloaded on first run inside the container. Subsequent starts are faster if you use the volume mount.

### Large image size

The image is ~2-3 GB due to PyTorch and sentence-transformers. To reduce size, consider using a GPU-optimized base image or pre-downloading the embedding model into a separate volume.

### Using Ollama (local LLM)

To use a local Ollama server instead of HuggingFace API, set these in your `.env`:

```env
USE_OLLAMA=true
OLLAMA_MODEL=mistral
OLLAMA_URL=http://host.docker.internal:11434
```

> Note: Use `host.docker.internal` to reach services running on your host machine from inside the container.
