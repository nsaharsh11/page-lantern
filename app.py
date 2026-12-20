"""Streamlit interface for Page Lantern."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from docuquery.config import (  # noqa: E402
    DEFAULT_MODELS,
    EMBEDDING_MODELS,
    LLMConfig,
    RAGConfig,
    SUPPORTED_PROVIDERS,
    recommended_min_similarity,
)
from docuquery.ingestion import load_pdf_bytes  # noqa: E402
from docuquery.rag_chain import RAGPipeline, RAGResponse, format_source_pages  # noqa: E402

SAMPLE_PDF_PATH = ROOT_DIR / "sample_docs" / "rag_technical_guide.pdf"
SAMPLE_QUESTIONS = (
    "Why do RAG pipelines use chunk overlap?",
    "What is Reciprocal Rank Fusion and what value of k is commonly used?",
    "Who won the 2022 FIFA World Cup?",
)


def render_reply(response: RAGResponse, retrieval_only: bool) -> None:
    st.markdown(response.answer)
    if response.source_pages and not retrieval_only:
        st.caption(f"Cited pages: {format_source_pages(response.source_pages)}")
    if response.chunks:
        with st.expander("Retrieved excerpts", expanded=retrieval_only):
            for chunk in response.chunks:
                st.caption(f"Page {chunk.page} · Similarity {chunk.score:.3f}")
                st.text(chunk.text)


def retrieve_preview(pipeline: RAGPipeline, question: str, top_k: int) -> RAGResponse:
    chunks, elapsed = pipeline.retrieve(question, top_k=top_k)
    below_threshold = not chunks or chunks[0].score < pipeline.rag_config.min_similarity
    return RAGResponse(
        question=question,
        answer=(
            "The best match fell below the similarity threshold."
            if below_threshold
            else "Here are the closest matches in the PDF."
        ),
        source_pages=[],
        chunks=chunks,
        retrieval_ms=elapsed,
        abstained=below_threshold,
    )


def main() -> None:
    st.set_page_config(page_title="Page Lantern", layout="wide")
    state = st.session_state
    state.setdefault("history", [])
    state.setdefault("pipeline", None)
    state.setdefault("index_key", None)
    state.setdefault("document_key", None)

    with st.sidebar:
        st.header("Document")
        uploaded = st.file_uploader("Upload a PDF", type=["pdf"])
        use_sample = uploaded is None and SAMPLE_PDF_PATH.is_file() and st.checkbox("Use the sample PDF")

        st.header("Answer settings")
        configured_provider = LLMConfig().provider
        provider = st.selectbox(
            "Provider",
            SUPPORTED_PROVIDERS,
            index=SUPPORTED_PROVIDERS.index(configured_provider) if configured_provider in SUPPORTED_PROVIDERS else 0,
        )
        defaults = LLMConfig(provider=provider)
        model_options = list(dict.fromkeys([defaults.resolved_model(), *DEFAULT_MODELS[provider]]))
        model_name = st.selectbox("Model", model_options, key=f"model_{provider}")
        api_key = None
        base_url = None
        if provider == "ollama":
            base_url = st.text_input("Ollama URL", value=defaults.resolved_base_url())
        else:
            api_key = st.text_input(
                "API key",
                type="password",
                key=f"api_key_{provider}",
                placeholder="Set in the server environment" if defaults.resolved_api_key() else "Enter your API key",
            ).strip() or None
        retrieval_only = st.checkbox(
            "Show excerpts only",
            value=provider != "ollama" and not (api_key or defaults.resolved_api_key()),
            key=f"retrieval_only_{provider}",
        )
        if not retrieval_only and provider != "ollama":
            st.caption("The provider receives your question and the excerpts used to answer it.")

        with st.expander("Retrieval settings"):
            defaults_rag = RAGConfig()
            embedding_models = dict(EMBEDDING_MODELS)
            if defaults_rag.embedding_model not in embedding_models.values():
                embedding_models[defaults_rag.embedding_model] = defaults_rag.embedding_model
            labels = list(embedding_models)
            embedding_label = st.selectbox(
                "Embedding model", labels,
                index=list(embedding_models.values()).index(defaults_rag.embedding_model),
            )
            embedding_model = embedding_models[embedding_label]
            chunk_size = st.number_input("Chunk size (tokens)", min_value=50, value=defaults_rag.chunk_size)
            chunk_overlap = st.number_input(
                "Chunk overlap (tokens)",
                min_value=0,
                max_value=chunk_size - 1,
                value=min(defaults_rag.chunk_overlap, chunk_size - 1),
            )
            top_k = st.number_input("Excerpts to retrieve", min_value=1, value=defaults_rag.top_k)

        if st.button("Clear chat"):
            state.history = []

    st.title("Page Lantern")
    st.caption("Ask a PDF a question and check the source pages.")

    pdf_bytes = None
    source_name = SAMPLE_PDF_PATH.name
    if uploaded is not None:
        pdf_bytes = uploaded.getvalue()
        source_name = uploaded.name
    elif use_sample:
        pdf_bytes = SAMPLE_PDF_PATH.read_bytes()
    document_key = (source_name, hashlib.sha256(pdf_bytes).digest()) if pdf_bytes is not None else None
    if document_key != state.document_key:
        state.document_key = document_key
        state.history = []
        state.pipeline = None
        state.index_key = None

    if pdf_bytes is None:
        st.info("Upload a PDF or open the sample from the sidebar.")
        return

    index_key = (document_key, chunk_size, chunk_overlap, embedding_model)
    if state.index_key != index_key:
        with st.spinner("Indexing PDF…"):
            try:
                config = RAGConfig(
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                    embedding_model=embedding_model,
                    min_similarity=recommended_min_similarity(embedding_model),
                )
                state.pipeline = RAGPipeline.from_ingestion(load_pdf_bytes(pdf_bytes, source_name), config)
                state.index_key = index_key
            except Exception as exc:
                st.error(f"Could not index the PDF. {exc}")
                return

    pipeline = state.pipeline
    ingestion = pipeline.ingestion
    st.text(f"{source_name} · {len(ingestion.documents)}/{ingestion.total_pages} pages indexed")
    if ingestion.looks_scanned:
        st.warning("This PDF has little selectable text. Run OCR on the PDF if pages are missing.")

    sample_question = None
    if use_sample and not state.history:
        for question in SAMPLE_QUESTIONS:
            if st.button(question):
                sample_question = question

    for response, was_preview in state.history:
        with st.chat_message("user"):
            st.markdown(response.question)
        with st.chat_message("assistant"):
            render_reply(response, was_preview)

    question = (st.chat_input("Ask about the PDF") or sample_question or "").strip()
    if not question:
        return

    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"), st.spinner("Searching PDF…"):
        try:
            if retrieval_only:
                response = retrieve_preview(pipeline, question, top_k)
            else:
                llm = LLMConfig(provider=provider, model=model_name, api_key=api_key, base_url=base_url)
                response = pipeline.ask(question, llm_config=llm, top_k=top_k)
        except Exception as exc:
            st.error(f"Could not answer. {exc}")
            return
        render_reply(response, retrieval_only)
    state.history.append((response, retrieval_only))


if __name__ == "__main__":
    main()
