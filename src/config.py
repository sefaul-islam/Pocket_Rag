import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    # Ollama connection & models
    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    llm_model: str = os.getenv("OLLAMA_MODEL", "qwen3:4b-instruct")
    embedding_model: str = os.getenv("OLLAMA_EMBED_MODEL", "all-minilm:l6-v2")

    # Generation limits
    temperature: float = 0.0
    num_ctx: int = 4096
    num_predict: int = 512  # bumped from 256 so JSON & answers don't cut off

    # Vector DB & data paths
    data_dir: str = os.getenv("DATA_DIR", "./data")
    chroma_dir: str = os.getenv("CHROMA_DIR", "./chroma_db")
    memory_db_path: str = os.getenv("MEMORY_DB_PATH","./storage/memory.db")
    collection_name: str = "pocketrag"

    # Chunking & retrieval knobs
    chunk_size: int = 600
    chunk_overlap: int = 100
    top_k: int = 4
    distance_threshold: float = 1.25
    rrf_k: int = 60

    # Conversation memory & agent guardrails
    history_max_tokens: int = 1000
    recursion_limit: int = 12


settings = Settings()