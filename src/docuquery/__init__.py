"""Page Lantern: Source-grounded PDF Q&A chatbot powered by RAG."""

from .config import (
    DEFAULT_MODELS,
    EMBEDDING_MODELS,
    LLMConfig,
    RAGConfig,
    SUPPORTED_PROVIDERS,
)
from .ingestion import PDFIngestionResult, chunk_documents, load_pdf_bytes, load_pdf_path
from .rag_chain import RAGPipeline, RAGResponse, RetrievedChunk, build_context, format_source_pages

__all__ = [
    "DEFAULT_MODELS",
    "EMBEDDING_MODELS",
    "LLMConfig",
    "PDFIngestionResult",
    "RAGConfig",
    "RAGPipeline",
    "RAGResponse",
    "RetrievedChunk",
    "SUPPORTED_PROVIDERS",
    "build_context",
    "chunk_documents",
    "format_source_pages",
    "load_pdf_bytes",
    "load_pdf_path",
]
