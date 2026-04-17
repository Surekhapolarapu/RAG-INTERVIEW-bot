"""
rag_pipeline.py - Core RAG (Retrieval-Augmented Generation) pipeline.

Handles:
  1. Embedding documents using sentence-transformers
  2. Storing/retrieving vectors in ChromaDB
  3. BM25 keyword search for hybrid retrieval
  4. Reciprocal Rank Fusion (RRF) to combine vector + BM25 results
  5. Building grounded prompts from retrieved context
  6. Calling an LLM (HuggingFace API or local Ollama) for answer generation
"""

import logging
import os
import pickle
import time

import requests

from config import Settings
from utils import Document, batch_list

logger = logging.getLogger(__name__)

# ChromaDB has a hard limit of 5461 items per add() call
CHROMA_BATCH_SIZE = 5000

# Minimum similarity score to consider a result relevant
SIMILARITY_THRESHOLD = 0.3

# Fallback message when no relevant answer is found
FALLBACK_MESSAGE = "I couldn't find this in the training data."

# BM25 index filename (stored alongside ChromaDB data)
BM25_INDEX_FILE = "bm25_index.pkl"


class RAGPipeline:
    """
    End-to-end RAG pipeline for interview question answering.

    Supports hybrid search (vector + BM25) combined via Reciprocal Rank Fusion.

    Usage:
        pipeline = RAGPipeline(settings)
        pipeline.init_chroma()          # Load existing DB or prepare new one
        pipeline.train(documents)        # Embed and store documents
        result = pipeline.query("What is polymorphism?")  # Ask a question
    """

    def __init__(self, settings: Settings):
        self.settings = settings
        self.embedder = None
        self.chroma_client = None
        self.collection = None
        self.is_trained = False

        # BM25 hybrid search state
        self.bm25_index = None
        self.bm25_corpus_texts = None
        self.bm25_corpus_docs = None

    # ------------------------------------------------------------------
    # Initialization
    # ------------------------------------------------------------------

    def _init_embedder(self):
        """Load the sentence-transformers embedding model (downloads on first run)."""
        if self.embedder is not None:
            return

        logger.info(f"Loading embedding model: {self.settings.embedding_model}")
        from sentence_transformers import SentenceTransformer

        self.embedder = SentenceTransformer(self.settings.embedding_model)
        logger.info("Embedding model loaded successfully")

    def init_chroma(self):
        """
        Initialize ChromaDB persistent client and collection.

        If the vector_db directory already has data from a previous training,
        the collection loads automatically — no retraining needed.
        Also loads the BM25 index if hybrid search is enabled.
        """
        if self.chroma_client is not None:
            return

        import chromadb

        persist_dir = os.path.abspath(self.settings.chroma_persist_dir)
        logger.info(f"Initializing ChromaDB at: {persist_dir}")
        self.chroma_client = chromadb.PersistentClient(path=persist_dir)

        self.collection = self.chroma_client.get_or_create_collection(
            name="interview_qa",
            metadata={"hnsw:space": "cosine"},
        )

        doc_count = self.collection.count()
        if doc_count > 0:
            self.is_trained = True
            logger.info(
                f"Loaded existing collection with {doc_count} documents. "
                "Ready to answer questions (no retraining needed)."
            )
            # Load BM25 index for hybrid search
            if self.settings.use_hybrid_search:
                self._load_bm25_index()
        else:
            logger.info("Empty collection created. Call /train to add documents.")

    # ------------------------------------------------------------------
    # BM25 index management
    # ------------------------------------------------------------------

    def _get_bm25_path(self) -> str:
        """Return the file path for the persisted BM25 index."""
        return os.path.join(self.settings.chroma_persist_dir, BM25_INDEX_FILE)

    def _build_bm25_index(self, texts: list[str], metadatas: list[dict]) -> None:
        """Build a BM25 index from the chunk texts and persist it to disk."""
        from rank_bm25 import BM25Okapi

        logger.info("Building BM25 index...")
        tokenized_corpus = [text.lower().split() for text in texts]
        self.bm25_index = BM25Okapi(tokenized_corpus)
        self.bm25_corpus_texts = texts
        self.bm25_corpus_docs = metadatas

        # Persist the BM25 object + corpus data together
        bm25_data = {
            "index": self.bm25_index,
            "texts": self.bm25_corpus_texts,
            "metadatas": self.bm25_corpus_docs,
        }
        bm25_path = self._get_bm25_path()
        with open(bm25_path, "wb") as f:
            pickle.dump(bm25_data, f)
        logger.info(f"BM25 index saved to {bm25_path}")

    def _load_bm25_index(self) -> None:
        """Load a previously persisted BM25 index from disk."""
        bm25_path = self._get_bm25_path()
        if not os.path.exists(bm25_path):
            logger.warning(
                f"BM25 index not found at {bm25_path}. "
                "Hybrid search will fall back to vector-only. Retrain to enable."
            )
            return

        logger.info(f"Loading BM25 index from {bm25_path}...")
        with open(bm25_path, "rb") as f:
            bm25_data = pickle.load(f)

        self.bm25_index = bm25_data["index"]
        self.bm25_corpus_texts = bm25_data["texts"]
        self.bm25_corpus_docs = bm25_data["metadatas"]
        logger.info(f"BM25 index loaded ({len(self.bm25_corpus_texts)} documents)")

    # ------------------------------------------------------------------
    # Training: embed documents and store in ChromaDB + build BM25 index
    # ------------------------------------------------------------------

    def train(self, documents: list[Document]) -> dict:
        """
        Embed all documents and store them in ChromaDB.
        Also builds a BM25 index for hybrid search.

        Returns:
            Dict with training stats (total_documents, total_chunks, status).
        """
        self._init_embedder()
        self.init_chroma()

        # Clear existing data to allow retraining with fresh data
        logger.info("Clearing existing collection for fresh training...")
        self.chroma_client.delete_collection("interview_qa")
        self.collection = self.chroma_client.get_or_create_collection(
            name="interview_qa",
            metadata={"hnsw:space": "cosine"},
        )

        # Clear existing BM25 index
        bm25_path = self._get_bm25_path()
        if os.path.exists(bm25_path):
            os.remove(bm25_path)
            logger.info("Cleared existing BM25 index")

        texts = [doc.page_content for doc in documents]
        metadatas = [
            {k: str(v) if v is not None else "" for k, v in doc.metadata.items()}
            for doc in documents
        ]

        # Step 1: Embed all texts at once
        logger.info(f"Embedding {len(texts)} chunks... (this may take a few minutes)")
        start_time = time.time()
        all_embeddings = self.embedder.encode(
            texts,
            show_progress_bar=True,
            batch_size=256,
        )
        embed_time = time.time() - start_time
        logger.info(f"Embedding complete in {embed_time:.1f}s")

        # Step 2: Batch-insert into ChromaDB
        logger.info(f"Inserting into ChromaDB in batches of {CHROMA_BATCH_SIZE}...")
        total_batches = (len(texts) + CHROMA_BATCH_SIZE - 1) // CHROMA_BATCH_SIZE

        for batch_num, i in enumerate(
            range(0, len(texts), CHROMA_BATCH_SIZE), start=1
        ):
            end = min(i + CHROMA_BATCH_SIZE, len(texts))
            batch_ids = [f"doc_{j}" for j in range(i, end)]

            self.collection.add(
                ids=batch_ids,
                embeddings=all_embeddings[i:end].tolist(),
                documents=texts[i:end],
                metadatas=metadatas[i:end],
            )
            logger.info(f"  Batch {batch_num}/{total_batches} inserted ({end}/{len(texts)} docs)")

        # Step 3: Build BM25 index for hybrid search
        if self.settings.use_hybrid_search:
            self._build_bm25_index(texts, metadatas)

        self.is_trained = True
        total_time = time.time() - start_time

        stats = {
            "total_documents": len(documents),
            "total_chunks": self.collection.count(),
            "embed_time_seconds": round(embed_time, 2),
            "total_time_seconds": round(total_time, 2),
            "status": "complete",
        }
        logger.info(f"Training complete! Stats: {stats}")
        return stats

    # ------------------------------------------------------------------
    # Search methods: vector, BM25, and hybrid fusion
    # ------------------------------------------------------------------

    def _vector_search(self, question: str, top_k: int) -> list[dict]:
        """Run vector similarity search via ChromaDB."""
        # Apply query prefix for bge-style models (no-op if prefix is empty)
        query_text = question
        if self.settings.query_prefix:
            query_text = self.settings.query_prefix + question

        q_embedding = self.embedder.encode([query_text])[0].tolist()

        results = self.collection.query(
            query_embeddings=[q_embedding],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )

        search_results = []
        for rank, (doc, meta, dist) in enumerate(zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ), start=1):
            similarity = round(1 - dist, 4)
            search_results.append({
                "text": doc,
                "metadata": meta,
                "similarity": similarity,
                "rank": rank,
            })
        return search_results

    def _bm25_search(self, question: str, top_k: int) -> list[dict]:
        """Run BM25 keyword search and return ranked results."""
        tokenized_query = question.lower().split()
        scores = self.bm25_index.get_scores(tokenized_query)

        # Get top_k indices sorted by score descending
        top_indices = sorted(
            range(len(scores)), key=lambda i: scores[i], reverse=True
        )[:top_k]

        results = []
        for rank, idx in enumerate(top_indices, start=1):
            results.append({
                "text": self.bm25_corpus_texts[idx],
                "metadata": self.bm25_corpus_docs[idx],
                "score": float(scores[idx]),
                "rank": rank,
            })
        return results

    @staticmethod
    def _reciprocal_rank_fusion(
        vector_results: list[dict],
        bm25_results: list[dict],
        vector_weight: float,
        bm25_weight: float,
        k: int = 60,
    ) -> list[dict]:
        """
        Combine vector and BM25 results using Reciprocal Rank Fusion.

        RRF score = weight * (1 / (k + rank))
        Using k=60 as per the original RRF paper (Cormack et al., 2009).
        """
        fused_scores = {}  # text -> {score, text, metadata, similarity}

        for result in vector_results:
            key = result["text"]
            rrf_score = vector_weight * (1.0 / (k + result["rank"]))
            fused_scores[key] = {
                "text": result["text"],
                "metadata": result["metadata"],
                "rrf_score": rrf_score,
                "similarity": result.get("similarity", 0),
            }

        for result in bm25_results:
            key = result["text"]
            rrf_score = bm25_weight * (1.0 / (k + result["rank"]))
            if key in fused_scores:
                fused_scores[key]["rrf_score"] += rrf_score
            else:
                fused_scores[key] = {
                    "text": result["text"],
                    "metadata": result["metadata"],
                    "rrf_score": rrf_score,
                    "similarity": 0,
                }

        # Sort by fused RRF score descending
        ranked = sorted(
            fused_scores.values(), key=lambda x: x["rrf_score"], reverse=True
        )
        return ranked

    # ------------------------------------------------------------------
    # Querying: retrieve context and generate answer
    # ------------------------------------------------------------------

    def query(self, question: str, top_k: int = 5) -> dict:
        """
        Answer an interview question using RAG.

        Uses hybrid search (vector + BM25 with RRF) when enabled,
        otherwise falls back to vector-only search.
        """
        if not self.is_trained:
            raise ValueError(
                "Pipeline not trained yet. Please call POST /train first."
            )

        self._init_embedder()

        use_hybrid = (
            self.settings.use_hybrid_search
            and self.bm25_index is not None
        )

        if use_hybrid:
            # Fetch more candidates from each search to give RRF good input
            fetch_k = top_k * 2

            vector_results = self._vector_search(question, fetch_k)
            bm25_results = self._bm25_search(question, fetch_k)

            fused = self._reciprocal_rank_fusion(
                vector_results,
                bm25_results,
                vector_weight=self.settings.vector_weight,
                bm25_weight=self.settings.bm25_weight,
            )

            # Take top_k from fused results
            sources = [
                {
                    "text": item["text"],
                    "metadata": item["metadata"],
                    "similarity": item["similarity"],
                }
                for item in fused[:top_k]
            ]
        else:
            # Vector-only fallback
            vector_results = self._vector_search(question, top_k)
            sources = [
                {
                    "text": r["text"],
                    "metadata": r["metadata"],
                    "similarity": r["similarity"],
                }
                for r in vector_results
            ]

        # Threshold check on best source
        best_similarity = sources[0]["similarity"] if sources else 0
        if best_similarity < SIMILARITY_THRESHOLD:
            return {
                "answer": FALLBACK_MESSAGE,
                "sources": sources,
                "question": question,
            }

        prompt = self._build_prompt(question, sources)
        answer = self._call_llm(prompt)

        return {
            "answer": answer,
            "sources": sources,
            "question": question,
        }

    # ------------------------------------------------------------------
    # Prompt building
    # ------------------------------------------------------------------

    def _build_prompt(self, question: str, sources: list[dict]) -> str:
        """
        Build a grounded prompt that instructs the LLM to answer
        ONLY from the provided context.
        """
        context_parts = []
        for i, source in enumerate(sources, 1):
            context_parts.append(f"--- Source {i} (similarity: {source['similarity']}) ---")
            context_parts.append(source["text"])

        context = "\n\n".join(context_parts)

        prompt = (
            "You are an expert interview coach. Your task is to answer the "
            "interview question below using ONLY the context provided. "
            "Do NOT use any outside knowledge.\n\n"
            "If the context does not contain enough information to answer "
            "the question, respond with: "
            '"I couldn\'t find this in the training data."\n\n'
            f"Context:\n{context}\n\n"
            f"Question: {question}\n\n"
            "Provide a clear, well-structured answer based strictly on the "
            "context above. Reference specific details from the sources."
        )
        return prompt

    # ------------------------------------------------------------------
    # LLM calling (HuggingFace API or Ollama)
    # ------------------------------------------------------------------

    def _call_llm(self, prompt: str) -> str:
        """
        Send the prompt to an LLM and return the generated answer.

        Supports two backends:
          - HuggingFace Inference API (free, cloud-based)
          - Ollama (free, runs locally)
        """
        if self.settings.use_ollama:
            return self._call_ollama(prompt)
        else:
            return self._call_huggingface(prompt)

    def _call_huggingface(self, prompt: str) -> str:
        """Call HuggingFace Inference API using the official InferenceClient."""
        from huggingface_hub import InferenceClient

        client = InferenceClient(token=self.settings.hf_api_key)

        for attempt in range(3):
            try:
                result = client.chat.completions.create(
                    model=self.settings.hf_model_id,
                    messages=[
                        {
                            "role": "system",
                            "content": (
                                "You are an expert interview coach. Answer questions "
                                "using ONLY the provided context. If the context doesn't "
                                "contain enough information, say: "
                                "\"I couldn't find this in the training data.\""
                            ),
                        },
                        {"role": "user", "content": prompt},
                    ],
                    max_tokens=512,
                    temperature=0.7,
                )
                return result.choices[0].message.content.strip()

            except Exception as e:
                error_msg = str(e)
                logger.error(
                    f"HuggingFace API error (attempt {attempt + 1}/3): {error_msg}"
                )

                if "not supported" in error_msg.lower() or "410" in error_msg:
                    return (
                        f"Model '{self.settings.hf_model_id}' is not available. "
                        "Update HF_MODEL_ID in .env to a supported model "
                        "(e.g., Qwen/Qwen2.5-Coder-32B-Instruct)."
                    )

                if attempt == 2:
                    return (
                        "Sorry, I encountered an error generating the answer. "
                        "Please check your HF_API_KEY in .env or try using Ollama. "
                        f"Error: {error_msg}"
                    )
                time.sleep(5)

        return "Failed to get a response from the LLM after multiple attempts."

    def _call_ollama(self, prompt: str) -> str:
        """Call a local Ollama instance for LLM generation."""
        url = f"{self.settings.ollama_url}/api/generate"
        payload = {
            "model": self.settings.ollama_model,
            "prompt": prompt,
            "stream": False,
        }

        try:
            response = requests.post(url, json=payload, timeout=120)
            response.raise_for_status()
            return response.json().get("response", "").strip()
        except requests.exceptions.ConnectionError:
            return (
                "Could not connect to Ollama. Make sure Ollama is running "
                f"at {self.settings.ollama_url}. "
                "Install from https://ollama.ai and run: ollama run mistral"
            )
        except requests.exceptions.RequestException as e:
            logger.error(f"Ollama API error: {e}")
            return f"Error calling Ollama: {str(e)}"
