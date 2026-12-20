"""FAISS vector store wrapper with cosine-similarity scoring."""

from __future__ import annotations

from typing import Sequence

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings


def l2_sq_to_cosine(l2_sq_distance: float) -> float:
    """Convert squared L2 distance between unit-normalized vectors to cosine similarity."""
    score = 1.0 - (float(l2_sq_distance) / 2.0)
    return max(-1.0, min(1.0, score))


def build_vector_store(
    chunks: Sequence[Document],
    embeddings: Embeddings,
) -> FAISS:
    """Build an in-memory FAISS index from chunked Documents."""
    if not chunks:
        raise ValueError("Cannot build a vector store from an empty chunk list.")
    return FAISS.from_documents(list(chunks), embeddings)


def retrieve_with_scores(
    vector_store: FAISS,
    query: str,
    top_k: int = 4,
) -> list[tuple[Document, float]]:
    """Return top_k (Document, cosine_similarity) pairs sorted highest similarity first."""
    results = vector_store.similarity_search_with_score(query, k=top_k)
    scored = [(doc, l2_sq_to_cosine(dist)) for doc, dist in results]
    scored.sort(key=lambda item: item[1], reverse=True)
    return scored
