"""
utils.py - Data loading, document creation, and text chunking utilities.

Handles reading the interview JSON files, converting them into LangChain
Document objects, and splitting long answers into smaller chunks.
"""

import glob
import json
import logging
from typing import Generator

from langchain_text_splitters import RecursiveCharacterTextSplitter

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Simple document class (avoids full langchain dependency)
# ---------------------------------------------------------------------------

class Document:
    """Lightweight document container with text content and metadata."""

    def __init__(self, page_content: str, metadata: dict | None = None):
        self.page_content = page_content
        self.metadata = metadata or {}


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_all_records(data_dir: str) -> list[dict]:
    """
    Load all interview records from chunk_*.json files.

    Args:
        data_dir: Directory containing the JSON chunk files.

    Returns:
        List of record dicts with non-empty answers.
    """
    # Find all chunk files sorted by name
    pattern = f"{data_dir}/chunk_*.json"
    files = sorted(glob.glob(pattern))

    if not files:
        raise FileNotFoundError(
            f"No chunk_*.json files found in '{data_dir}'. "
            "Make sure your JSON data files are in the correct directory."
        )

    all_records = []
    skipped = 0

    for filepath in files:
        logger.info(f"Loading {filepath}...")
        with open(filepath, "r", encoding="utf-8") as f:
            records = json.load(f)

        # Filter out records with empty/missing answers
        for record in records:
            answer = (record.get("answer_preview") or "").strip()
            if answer:
                all_records.append(record)
            else:
                skipped += 1

        logger.info(f"  -> {len(records)} records loaded from {filepath}")

    logger.info(
        f"Total records loaded: {len(all_records)} "
        f"(skipped {skipped} with empty answers)"
    )
    return all_records


# ---------------------------------------------------------------------------
# Document creation
# ---------------------------------------------------------------------------

def format_role(role: str) -> str:
    """Convert role slug to readable format. e.g. 'ai-ml-engineer' -> 'AI ML Engineer'."""
    return role.replace("-", " ").title()


def records_to_documents(records: list[dict]) -> list[Document]:
    """
    Convert raw JSON records into Document objects for embedding.

    Each document's text includes the question, role, company, and answer
    so that the embedding captures the full context. Metadata is attached
    for filtering and display.

    Args:
        records: List of interview record dicts.

    Returns:
        List of Document objects.
    """
    documents = []

    for idx, record in enumerate(records):
        question = record.get("question", "")
        answer = record.get("answer_preview", "")
        role = record.get("first_role", "unknown")
        company = record.get("company", "unknown")

        # Build the text content that will be embedded
        page_content = (
            f"Question: {question}\n"
            f"Role: {format_role(role)}\n"
            f"Company: {company}\n"
            f"Answer: {answer}"
        )

        # Metadata for retrieval display (not embedded, but stored alongside)
        metadata = {
            "question": question,
            "topic": role,
            "company": company,
            "source_id": str(idx),
        }

        documents.append(Document(page_content=page_content, metadata=metadata))

    logger.info(f"Created {len(documents)} documents from records")
    return documents


# ---------------------------------------------------------------------------
# Text chunking
# ---------------------------------------------------------------------------

def chunk_documents(
    documents: list[Document],
    chunk_size: int = 500,
    chunk_overlap: int = 50,
) -> list[Document]:
    """
    Split long documents into smaller chunks for better retrieval.

    Most interview answers are short (~500 chars) and produce a single chunk.
    Longer answers get split so that each piece fits the embedding model's
    sweet spot.

    Args:
        documents: List of Document objects.
        chunk_size: Maximum characters per chunk.
        chunk_overlap: Overlap between consecutive chunks.

    Returns:
        List of chunked Document objects (>= input count).
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunked_docs = []

    for doc in documents:
        # If the document is short enough, keep it as-is
        if len(doc.page_content) <= chunk_size:
            chunked_docs.append(doc)
        else:
            # Split into smaller pieces, each inheriting parent metadata
            texts = splitter.split_text(doc.page_content)
            for i, text in enumerate(texts):
                chunk_meta = {**doc.metadata, "chunk_index": str(i)}
                chunked_docs.append(Document(page_content=text, metadata=chunk_meta))

    logger.info(
        f"Chunking complete: {len(documents)} documents -> {len(chunked_docs)} chunks"
    )
    return chunked_docs


# ---------------------------------------------------------------------------
# Batch helper
# ---------------------------------------------------------------------------

def batch_list(items: list, batch_size: int) -> Generator[list, None, None]:
    """Yield successive batches of `batch_size` from `items`."""
    for i in range(0, len(items), batch_size):
        yield items[i : i + batch_size]
