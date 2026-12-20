"""Sentence-transformers embedding loader with lightweight caching."""

from __future__ import annotations

from functools import lru_cache

from langchain_huggingface import HuggingFaceEmbeddings


@lru_cache(maxsize=4)
def get_embedding_model(
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    device: str = "cpu",
) -> HuggingFaceEmbeddings:
    """Load and cache a normalized Sentence-Transformers embedding model.

    Normalizing embeddings to unit length ensures L2 distance in FAISS maps
    directly to cosine similarity: cos_sim = 1 - (l2_sq / 2).
    """
    return HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": device},
        encode_kwargs={"normalize_embeddings": True, "batch_size": 32},
    )
