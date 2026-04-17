"""
main.py - FastAPI backend-only API for Interview Question Answering.

Endpoints:
    GET  /health  → Server health check
    GET  /status  → Vector DB and model status
    POST /train   → Trigger training (load JSON, embed, store)
    POST /ask     → Ask a question, get RAG-powered answer

Run with:
    uvicorn main:app --reload --reload-exclude vector_db --host 0.0.0.0 --port 8000
"""

import asyncio
import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from config import settings
from rag_pipeline import RAGPipeline
from schemas import (
    AskRequest,
    AskResponse,
    HealthResponse,
    StatusResponse,
    TrainResponse,
)
from utils import chunk_documents, load_all_records, records_to_documents

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# RAG Pipeline (shared across all requests)
# ---------------------------------------------------------------------------

pipeline = RAGPipeline(settings)

# ---------------------------------------------------------------------------
# App lifecycle
# ---------------------------------------------------------------------------


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize ChromaDB on startup. Training only happens via POST /train."""
    logger.info("Starting Interview QA Bot...")
    start = time.time()
    pipeline.init_chroma()
    init_time = time.time() - start

    if pipeline.is_trained:
        doc_count = pipeline.collection.count()
        logger.info(
            f"Existing vector DB found, loading... ({doc_count} documents, "
            f"{init_time:.2f}s)"
        )
    else:
        logger.info(
            "No data found. Use POST /train to load and embed documents."
        )
    yield
    logger.info("Shutting down Interview QA Bot...")


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Interview QA Bot API",
    description=(
        "Backend API for answering interview questions using RAG "
        "(Retrieval-Augmented Generation) with ChromaDB and SentenceTransformers."
    ),
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """Check if the service is running and whether training data is loaded."""
    doc_count = pipeline.collection.count() if pipeline.collection else 0
    return HealthResponse(
        status="ok",
        is_trained=pipeline.is_trained,
        document_count=doc_count,
    )


@app.get("/status", response_model=StatusResponse, tags=["Health"])
async def status():
    """Return detailed system status: model info, DB config, search settings."""
    doc_count = pipeline.collection.count() if pipeline.collection else 0
    return StatusResponse(
        is_trained=pipeline.is_trained,
        document_count=doc_count,
        embedding_model=settings.embedding_model,
        chroma_persist_dir=settings.chroma_persist_dir,
        hybrid_search=settings.use_hybrid_search,
        bm25_weight=settings.bm25_weight,
        vector_weight=settings.vector_weight,
    )


@app.post("/train", response_model=TrainResponse, tags=["Training"])
def train_endpoint():
    """
    Load interview JSON data, chunk it, embed it, and store in ChromaDB.

    This is a sync function so FastAPI runs it in a threadpool, keeping the
    event loop free for /health checks while training is in progress.
    """
    start_time = time.time()

    try:
        logger.info("Step 1/4: Loading interview data...")
        records = load_all_records(settings.data_dir)

        logger.info("Step 2/4: Creating documents...")
        documents = records_to_documents(records)

        logger.info("Step 3/4: Chunking documents...")
        chunked = chunk_documents(
            documents,
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )

        logger.info("Step 4/4: Embedding and storing in vector database...")
        result = pipeline.train(chunked)

        elapsed = time.time() - start_time
        logger.info(f"Training complete in {elapsed:.1f}s")

        return TrainResponse(
            status="complete",
            total_records=len(records),
            total_chunks=result["total_chunks"],
            time_seconds=round(elapsed, 2),
        )

    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.error(f"Training failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Training failed: {str(e)}")


@app.post("/ask", response_model=AskResponse, tags=["Chat"])
async def ask_endpoint(req: AskRequest):
    """
    Ask an interview question and get a RAG-powered answer.

    Retrieves the most similar chunks from the training data, then uses
    an LLM to generate an answer grounded in that context.
    """
    if not pipeline.is_trained:
        raise HTTPException(
            status_code=400,
            detail="Pipeline not trained yet. Please call POST /train first.",
        )

    try:
        result = await asyncio.to_thread(
            pipeline.query, req.question, req.top_k
        )
        return AskResponse(**result)

    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Query failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Query failed: {str(e)}")


# ---------------------------------------------------------------------------
# Global exception handler
# ---------------------------------------------------------------------------


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """Catch unhandled exceptions and return a clean JSON error."""
    logger.error(f"Unhandled error: {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={"detail": f"Internal server error: {str(exc)}"},
    )
