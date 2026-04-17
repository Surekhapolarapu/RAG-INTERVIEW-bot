"""
config.py - Centralized application settings.

Loads all configuration from the .env file using pydantic-settings.
Every other module imports `settings` from here.
"""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables / .env file."""

    # --- HuggingFace ---
    hf_api_key: str = "hf_your_token_here"
    hf_model_id: str = "mistralai/Mistral-7B-Instruct-v0.3"

    # --- Embedding model ---
    embedding_model: str = "./models/bge-base-en-v1.5"
    query_prefix: str = "Represent this sentence for retrieving relevant passages: "

    # --- Hybrid search ---
    use_hybrid_search: bool = True
    bm25_weight: float = 0.3
    vector_weight: float = 0.7

    # --- ChromaDB ---
    chroma_persist_dir: str = "./vector_db"

    # --- Data ---
    data_dir: str = "./"

    # --- Chunking ---
    chunk_size: int = 1000
    chunk_overlap: int = 50
    

    # --- Retrieval ---
    top_k: int = 5

    # --- Ollama (local LLM alternative) ---
    use_ollama: bool = False
    ollama_model: str = "mistral"
    ollama_url: str = "http://localhost:11434"

    # Tell pydantic-settings to read from .env file
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")


# Single shared settings instance used across the app
settings = Settings()
