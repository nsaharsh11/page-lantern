"""Unit tests for Page Lantern ingestion, chunking, vector math, RAG chain, and eval metrics."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from pypdf import PdfReader

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
EVAL_DIR = ROOT_DIR / "eval"
for path in (SRC_DIR, EVAL_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from docuquery.config import ABSTENTION_PHRASE, RAGConfig  # noqa: E402
from docuquery.ingestion import PDFIngestionResult, chunk_documents, load_pdf_path  # noqa: E402
from docuquery.rag_chain import (  # noqa: E402
    RAGPipeline,
    RetrievedChunk,
    build_context,
    format_source_pages,
    is_abstention,
)
from docuquery.vectorstore import build_vector_store, l2_sq_to_cosine, retrieve_with_scores  # noqa: E402
from evaluate import compute_term_recall, compute_token_f1  # noqa: E402


class DeterministicHashEmbeddings(Embeddings):
    """Tiny offline embedding stub producing unit-normalized keyword-sensitive vectors."""

    VOCAB = ("overlap", "faiss", "cosine", "chunk", "page", "rrf", "bm25", "ollama", "docker")

    def _encode(self, text: str) -> list[float]:
        lowered = text.lower()
        vec = np.zeros(len(self.VOCAB) + 1, dtype=np.float32)
        for idx, word in enumerate(self.VOCAB):
            if word in lowered:
                vec[idx] = 1.0
        if np.linalg.norm(vec) == 0.0:
            vec[-1] = 1.0
        return (vec / np.linalg.norm(vec)).tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._encode(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._encode(text)


def test_rag_config_validation() -> None:
    cfg = RAGConfig(chunk_size=500, chunk_overlap=75, top_k=4)
    assert cfg.chunk_size == 500
    with pytest.raises(ValueError):
        RAGConfig(chunk_size=30, chunk_overlap=0)
    with pytest.raises(ValueError):
        RAGConfig(chunk_size=200, chunk_overlap=200)
    with pytest.raises(ValueError):
        RAGConfig(top_k=0)


def test_l2_sq_to_cosine_bounds() -> None:
    assert l2_sq_to_cosine(0.0) == pytest.approx(1.0)
    assert l2_sq_to_cosine(2.0) == pytest.approx(0.0)
    assert l2_sq_to_cosine(4.0) == pytest.approx(-1.0)
    assert l2_sq_to_cosine(-0.5) == pytest.approx(1.0)


def test_chunk_documents_preserves_page_metadata() -> None:
    docs = [
        Document(
            page_content=" ".join(["sentence"] * 700),
            metadata={"source": "sample.pdf", "page": 3, "total_pages": 10},
        )
    ]
    chunks = chunk_documents(docs, chunk_size=250, chunk_overlap=50)
    assert len(chunks) >= 2
    for idx, ch in enumerate(chunks):
        assert ch.metadata["page"] == 3
        assert ch.metadata["source"] == "sample.pdf"
        assert ch.metadata["chunk_id"] == idx


def test_scanned_pdf_detection_heuristic() -> None:
    scanned = PDFIngestionResult(
        source_name="scan.pdf",
        total_pages=5,
        documents=[],
        empty_pages=[1, 2, 3, 4, 5],
        total_chars=0,
    )
    assert scanned.looks_scanned is True

    digital = PDFIngestionResult(
        source_name="paper.pdf",
        total_pages=2,
        documents=[
            Document(page_content="a" * 500, metadata={"page": 1}),
            Document(page_content="b" * 500, metadata={"page": 2}),
        ],
        empty_pages=[],
        total_chars=1000,
    )
    assert digital.looks_scanned is False


def test_vector_store_and_rag_pipeline_grounding() -> None:
    chunks = [
        Document(page_content="Chunk overlap preserves context across boundaries.", metadata={"page": 3, "chunk_id": 0, "source": "doc.pdf"}),
        Document(page_content="FAISS handles exact flat cosine search in milliseconds.", metadata={"page": 5, "chunk_id": 1, "source": "doc.pdf"}),
        Document(page_content="RRF merges BM25 and dense rankings with k=60.", metadata={"page": 7, "chunk_id": 2, "source": "doc.pdf"}),
    ]
    embeddings = DeterministicHashEmbeddings()
    store = build_vector_store(chunks, embeddings)
    hits = retrieve_with_scores(store, "How does RRF combine BM25?", top_k=2)
    assert hits[0][0].metadata["page"] == 7
    assert hits[0][1] > 0.9

    ingestion = PDFIngestionResult(
        source_name="doc.pdf",
        total_pages=7,
        documents=chunks,
        empty_pages=[],
        total_chars=200,
    )
    pipeline = RAGPipeline(
        vector_store=store,
        chunks=chunks,
        ingestion=ingestion,
        rag_config=RAGConfig(top_k=2, min_similarity=0.3),
    )

    # In-scope answer with mocked LLM
    fake_llm = FakeListChatModel(responses=["RRF merges BM25 and dense rankings using k=60 (p. 7)."])
    resp = pipeline.ask("How does RRF combine BM25?", llm=fake_llm)
    assert not resp.abstained
    assert len(resp.chunks) == 2
    assert resp.source_pages == [7]
    assert "k=60" in resp.answer

    for answer in ("RRF merges rankings.", "RRF merges rankings (p. 7) (p. 99)."):
        model = FakeListChatModel(responses=[answer])
        unsupported = pipeline.ask("How does RRF combine BM25?", llm=model)
        assert unsupported.abstained
        assert unsupported.source_pages == []
        assert unsupported.answer == ABSTENTION_PHRASE

    # Out-of-scope short-circuits before calling LLM
    oos_resp = pipeline.ask("sourdough baking recipe", llm=FakeListChatModel(responses=["SHOULD NOT CALL"]))
    assert oos_resp.abstained is True
    assert oos_resp.answer == ABSTENTION_PHRASE
    assert oos_resp.source_pages == []


def test_formatting_and_abstention_helpers() -> None:
    assert format_source_pages([]) == "None"
    assert format_source_pages([4]) == "Page 4"
    assert format_source_pages([7, 2, 7, 4]) == "Pages 2, 4, 7"
    assert is_abstention("I don't know based on the provided document.") is True
    assert is_abstention("Chunk overlap preserves boundary context (p. 3).") is False

    ctx = build_context([RetrievedChunk(text="Hello", page=2, chunk_id=0, source="a.pdf", score=0.8123)])
    assert "[Excerpt 1 | Page 2 | Score 0.812]" in ctx


def test_eval_metrics_and_dataset_integrity() -> None:
    assert compute_token_f1("Lewis et al. 2020", "Lewis et al. 2020") == pytest.approx(1.0)
    assert compute_token_f1("completely wrong", "Lewis 2020") == pytest.approx(0.0)
    assert compute_term_recall("Uses RRF with k=60 constant", ["RRF", "60"]) == pytest.approx(1.0)
    assert compute_term_recall("Uses RRF only", ["RRF", "60"]) == pytest.approx(0.5)

    dataset_path = ROOT_DIR / "eval" / "qa_dataset.json"
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    assert len(dataset) == 40
    answerable = [d for d in dataset if d["answerable"]]
    oos = [d for d in dataset if not d["answerable"]]
    assert len(answerable) == 35
    assert len(oos) == 5
    for item in answerable:
        assert item["expected_pages"], f"{item['id']} missing expected_pages"
    for item in oos:
        assert item["expected_pages"] == []


def test_sample_pdf_loads_when_present() -> None:
    pdf_path = ROOT_DIR / "sample_docs" / "rag_technical_guide.pdf"
    if not pdf_path.exists():
        pytest.skip("Sample PDF not generated yet")
    assert len(PdfReader(pdf_path, strict=True).pages) == 14
    result = load_pdf_path(pdf_path)
    assert result.total_pages == 14
    assert not result.looks_scanned
    chunks = chunk_documents(result.documents, chunk_size=500, chunk_overlap=75)
    assert len(chunks) >= 14
