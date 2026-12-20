"""PDF ingestion and token-aware chunking with page metadata."""

from __future__ import annotations

import io
import re
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader


@dataclass
class PDFIngestionResult:
    """Loaded PDF pages plus extraction quality diagnostics."""

    source_name: str
    total_pages: int
    documents: list[Document]
    empty_pages: list[int]
    total_chars: int

    @property
    def looks_scanned(self) -> bool:
        """Heuristic flag when most pages contain little or no extractable text."""
        if self.total_pages == 0:
            return True
        avg_chars = self.total_chars / self.total_pages
        empty_ratio = len(self.empty_pages) / self.total_pages
        return avg_chars < 60 or empty_ratio > 0.6


def _clean_page_text(text: str) -> str:
    """Normalize whitespace and stray hyphenation artifacts without destroying structure."""
    if not text:
        return ""
    # Replace non-breaking spaces and Windows line endings
    text = text.replace("\u00a0", " ").replace("\r\n", "\n").replace("\r", "\n")
    # Collapse runs of 3+ blank lines to 2
    text = re.sub(r"\n{3,}", "\n\n", text)
    # Collapse repeated spaces/tabs inside lines
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()


def _extract_from_reader(reader: PdfReader, source_name: str) -> PDFIngestionResult:
    """Extract per-page LangChain Documents from an open PdfReader."""
    documents: list[Document] = []
    empty_pages: list[int] = []
    total_chars = 0

    for idx, page in enumerate(reader.pages, start=1):
        raw_text = page.extract_text() or ""
        cleaned = _clean_page_text(raw_text)
        if not cleaned:
            empty_pages.append(idx)
            continue

        total_chars += len(cleaned)
        documents.append(
            Document(
                page_content=cleaned,
                metadata={
                    "source": source_name,
                    "page": idx,
                    "total_pages": len(reader.pages),
                },
            )
        )

    return PDFIngestionResult(
        source_name=source_name,
        total_pages=len(reader.pages),
        documents=documents,
        empty_pages=empty_pages,
        total_chars=total_chars,
    )


def load_pdf_path(pdf_path: str | Path) -> PDFIngestionResult:
    """Load a PDF from disk and return per-page Documents with 1-indexed page numbers."""
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF file not found: {path}")
    reader = PdfReader(str(path))
    return _extract_from_reader(reader, source_name=path.name)


def load_pdf_bytes(data: bytes | BinaryIO, source_name: str = "uploaded.pdf") -> PDFIngestionResult:
    """Load a PDF from raw bytes or a file-like object (e.g., Streamlit uploader)."""
    stream = io.BytesIO(data) if isinstance(data, (bytes, bytearray)) else data
    reader = PdfReader(stream)
    return _extract_from_reader(reader, source_name=source_name)


def chunk_documents(
    documents: list[Document],
    chunk_size: int = 500,
    chunk_overlap: int = 75,
    encoding_name: str = "cl100k_base",
) -> list[Document]:
    """Split per-page Documents into ~chunk_size token chunks preserving page metadata.

    Using tiktoken's cl100k_base encoder gives predictable token counts close to modern
    LLM tokenizers while keeping chunk boundaries clean via recursive separators.
    """
    if not documents:
        return []

    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        encoding_name=encoding_name,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " ", ""],
    )

    raw_chunks = splitter.split_documents(documents)
    chunks: list[Document] = []
    for chunk_idx, doc in enumerate(raw_chunks):
        metadata = dict(doc.metadata)
        metadata["chunk_id"] = chunk_idx
        chunks.append(Document(page_content=doc.page_content.strip(), metadata=metadata))
    return chunks
