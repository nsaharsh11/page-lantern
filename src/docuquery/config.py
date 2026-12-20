"""Configuration dataclasses and defaults for DocuQuery RAG."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Literal

from dotenv import load_dotenv

load_dotenv()

ProviderName = Literal["groq", "gemini", "openai", "ollama"]

SUPPORTED_PROVIDERS: tuple[ProviderName, ...] = ("groq", "gemini", "openai", "ollama")

DEFAULT_MODELS: dict[str, list[str]] = {
    "groq": [
        "llama-3.1-8b-instant",
        "llama-3.3-70b-versatile",
        "mixtral-8x7b-32768",
    ],
    "gemini": [
        "gemini-2.0-flash",
        "gemini-1.5-flash",
        "gemini-1.5-pro",
    ],
    "openai": [
        "gpt-4o-mini",
        "gpt-4o",
    ],
    "ollama": [
        "llama3.2",
        "mistral",
        "qwen2.5:7b",
    ],
}

EMBEDDING_MODELS: dict[str, str] = {
    "all-MiniLM-L6-v2 (Fast, 384d)": "sentence-transformers/all-MiniLM-L6-v2",
    "bge-small-en-v1.5 (Balanced, 384d)": "BAAI/bge-small-en-v1.5",
    "multi-qa-MiniLM-L6-cos-v1 (QA-tuned, 384d)": "sentence-transformers/multi-qa-MiniLM-L6-cos-v1",
}

DEFAULT_EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
)

# Empirically calibrated default cosine thresholds per embedding model.
# BGE scores compress higher than MiniLM scores (see eval/results.json).
MODEL_MIN_SIMILARITY: dict[str, float] = {
    "sentence-transformers/all-MiniLM-L6-v2": 0.15,
    "BAAI/bge-small-en-v1.5": 0.55,
    "sentence-transformers/multi-qa-MiniLM-L6-cos-v1": 0.22,
}


def recommended_min_similarity(model_name: str, fallback: float = 0.15) -> float:
    """Return a calibrated cosine-similarity abstention threshold for an embedding model."""
    return MODEL_MIN_SIMILARITY.get(model_name, fallback)


ABSTENTION_PHRASE = "I don't know based on the provided document."


@dataclass(frozen=True)
class RAGConfig:
    """Chunking, embedding, and retrieval parameters."""

    chunk_size: int = field(default_factory=lambda: int(os.getenv("CHUNK_SIZE", "500")))
    chunk_overlap: int = field(
        default_factory=lambda: int(os.getenv("CHUNK_OVERLAP", "75"))
    )
    top_k: int = field(default_factory=lambda: int(os.getenv("TOP_K", "4")))
    embedding_model: str = field(default_factory=lambda: DEFAULT_EMBEDDING_MODEL)
    min_similarity: float = 0.15

    def __post_init__(self) -> None:
        if self.chunk_size < 50:
            raise ValueError(f"chunk_size must be >= 50, got {self.chunk_size}")
        if self.chunk_overlap < 0 or self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                f"chunk_overlap ({self.chunk_overlap}) must be in [0, chunk_size={self.chunk_size})"
            )
        if self.top_k < 1:
            raise ValueError(f"top_k must be >= 1, got {self.top_k}")


@dataclass(frozen=True)
class LLMConfig:
    """LLM provider selection and generation parameters."""

    provider: ProviderName = field(
        default_factory=lambda: os.getenv("LLM_PROVIDER", "groq").lower()  # type: ignore[return-value]
    )
    model: str | None = None
    api_key: str | None = None
    base_url: str | None = None
    temperature: float = 0.0
    max_tokens: int = 512

    def resolved_model(self) -> str:
        """Return explicit model name, env override, or provider default."""
        if self.model:
            return self.model
        env_var = f"{self.provider.upper()}_MODEL"
        env_val = os.getenv(env_var)
        if env_val:
            return env_val
        return DEFAULT_MODELS[self.provider][0]

    def resolved_api_key(self) -> str | None:
        """Return explicit API key or matching environment variable."""
        if self.api_key:
            return self.api_key.strip()
        if self.provider == "groq":
            return os.getenv("GROQ_API_KEY") or None
        if self.provider == "gemini":
            return os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or None
        if self.provider == "openai":
            return os.getenv("OPENAI_API_KEY") or None
        return None

    def resolved_base_url(self) -> str:
        """Return Ollama base URL."""
        if self.base_url:
            return self.base_url
        return os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
