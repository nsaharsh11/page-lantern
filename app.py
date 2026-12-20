"""DocuQuery: Source-grounded PDF Q&A Chatbot (Streamlit UI)."""

from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

import streamlit as st

# Ensure local src/ package is importable when launched from any cwd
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
from docuquery.ingestion import PDFIngestionResult, load_pdf_bytes  # noqa: E402
from docuquery.llm import LLMConfigurationError  # noqa: E402
from docuquery.rag_chain import RAGPipeline, RetrievedChunk, format_source_pages  # noqa: E402

SAMPLE_PDF_PATH = ROOT_DIR / "sample_docs" / "rag_technical_guide.pdf"

SAMPLE_QUESTIONS = [
    "Why do RAG pipelines use chunk overlap?",
    "What is Reciprocal Rank Fusion and what value of k is commonly used?",
    "How do you convert squared L2 distance of normalized vectors to cosine similarity?",
    "How much do 1,000 RAG queries cost according to the guide?",
    "Who won the 2022 FIFA World Cup?",
]

st.set_page_config(
    page_title="DocuQuery — PDF Q&A (RAG)",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
.block-container {
    padding-top: 2.2rem;
}
.stats-bar {
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    margin: 10px 0 6px 0;
}
.stat-pill {
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 8px;
    padding: 8px 12px;
    font-size: 0.84rem;
    color: #334155;
}
.stat-pill b {
    color: #0f172a;
}
.page-badge {
    display: inline-block;
    background: #eff6ff;
    color: #1d4ed8;
    border: 1px solid #bfdbfe;
    border-radius: 999px;
    padding: 2px 10px;
    font-size: 0.78rem;
    font-weight: 600;
    margin-right: 6px;
    margin-top: 4px;
}
.abstain-badge {
    display: inline-block;
    background: #fef2f2;
    color: #b91c1c;
    border: 1px solid #fecaca;
    border-radius: 999px;
    padding: 2px 10px;
    font-size: 0.78rem;
    font-weight: 600;
    margin-top: 4px;
}
.preview-badge {
    display: inline-block;
    background: #fefce8;
    color: #a16207;
    border: 1px solid #fde68a;
    border-radius: 999px;
    padding: 2px 10px;
    font-size: 0.78rem;
    font-weight: 600;
    margin-top: 4px;
}
.metric-row {
    font-size: 0.78rem;
    color: #64748b;
    margin-top: 6px;
}
.chunk-card {
    background: #f8fafc;
    border-left: 3px solid #2563eb;
    padding: 10px 12px;
    border-radius: 6px;
    margin-bottom: 8px;
    font-size: 0.88rem;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def _build_cached_pipeline(
    pdf_hash: str,
    pdf_bytes: bytes,
    source_name: str,
    chunk_size: int,
    chunk_overlap: int,
    embedding_model: str,
    top_k: int,
) -> RAGPipeline:
    """Cache indexing keyed by document hash + chunking/embedding parameters."""
    _ = pdf_hash  # explicit cache key component
    ingestion = load_pdf_bytes(pdf_bytes, source_name=source_name)
    config = RAGConfig(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        top_k=top_k,
        embedding_model=embedding_model,
        min_similarity=recommended_min_similarity(embedding_model),
    )
    return RAGPipeline.from_ingestion(ingestion, config)


def _render_sources(
    pages: list[int],
    chunks: list[dict],
    abstained: bool,
    retrieval_only: bool,
    retrieval_ms: float,
    generation_ms: float,
) -> None:
    """Render page citation badges and expandable retrieved evidence cards."""
    badges = []
    if retrieval_only:
        badges.append('<span class="preview-badge">Retrieval-only preview</span>')
    if abstained:
        badges.append('<span class="abstain-badge">Out of scope — abstained</span>')
    elif pages:
        for p in sorted(set(pages)):
            badges.append(f'<span class="page-badge">p. {p}</span>')

    if badges:
        st.markdown(" ".join(badges), unsafe_allow_html=True)

    timing = f"Retrieval: {retrieval_ms:.1f} ms"
    if not retrieval_only and generation_ms > 0:
        timing += f" • Generation: {generation_ms:.0f} ms"
    st.markdown(f'<div class="metric-row">{timing}</div>', unsafe_allow_html=True)

    if chunks:
        label = (
            f"View retrieved evidence ({len(chunks)} chunks — {format_source_pages([c['page'] for c in chunks])})"
        )
        with st.expander(label, expanded=retrieval_only):
            for idx, chunk in enumerate(chunks, start=1):
                st.markdown(
                    f"**Excerpt {idx}** — Page **{chunk['page']}** · "
                    f"Cosine similarity: `{chunk['score']:.3f}` · Chunk `#{chunk['chunk_id']}`"
                )
                st.markdown(
                    f'<div class="chunk-card">{chunk["text"].replace("<", "&lt;").replace(">", "&gt;")}</div>',
                    unsafe_allow_html=True,
                )


def _serialize_chunks(chunks: list[RetrievedChunk]) -> list[dict]:
    return [
        {
            "text": c.text,
            "page": c.page,
            "chunk_id": c.chunk_id,
            "source": c.source,
            "score": c.score,
        }
        for c in chunks
    ]


def _init_session_state() -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "use_sample" not in st.session_state:
        st.session_state.use_sample = False
    if "pending_question" not in st.session_state:
        st.session_state.pending_question = None


def _env_key_for_provider(provider: str) -> str:
    if provider == "groq":
        return os.getenv("GROQ_API_KEY", "")
    if provider == "gemini":
        return os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY", "")
    if provider == "openai":
        return os.getenv("OPENAI_API_KEY", "")
    return ""


def main() -> None:
    _init_session_state()

    # ---------- Sidebar ----------
    with st.sidebar:
        st.title("📄 DocuQuery")
        st.caption("Source-grounded PDF Q&A with page citations")

        st.subheader("1. Document")
        uploaded_file = st.file_uploader(
            "Upload a PDF",
            type=["pdf"],
            help="Text-based PDFs (textbooks, papers, policies) work best. Scanned PDFs require OCR.",
        )

        if SAMPLE_PDF_PATH.exists():
            if st.button("Load sample RAG guide (14 pp.)", use_container_width=True):
                st.session_state.use_sample = True
                st.session_state.messages = []
                st.rerun()
            if st.session_state.use_sample and st.button("Unload sample PDF", use_container_width=True):
                st.session_state.use_sample = False
                st.session_state.messages = []
                st.rerun()

        st.divider()
        st.subheader("2. LLM Provider")
        default_provider = os.getenv("LLM_PROVIDER", "groq").lower()
        provider_idx = (
            SUPPORTED_PROVIDERS.index(default_provider)
            if default_provider in SUPPORTED_PROVIDERS
            else 0
        )
        provider = st.selectbox(
            "Provider",
            options=list(SUPPORTED_PROVIDERS),
            index=provider_idx,
            format_func=lambda p: p.capitalize(),
        )
        model_name = st.selectbox(
            "Model",
            options=DEFAULT_MODELS[provider],
            index=0,
        )

        api_key = ""
        base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        if provider == "ollama":
            base_url = st.text_input("Ollama Base URL", value=base_url)
            st.caption("Ensure `ollama serve` is running locally with the selected model pulled.")
        else:
            env_key = _env_key_for_provider(provider)
            api_key = st.text_input(
                f"{provider.capitalize()} API Key",
                value=env_key,
                type="password",
                help="Stored only in your current browser session or .env file.",
            )

        retrieval_only = st.checkbox(
            "Retrieval-only preview (no LLM call)",
            value=bool(provider != "ollama" and not api_key),
            help="Test chunking, embeddings, and page retrieval without an API key.",
        )

        st.divider()
        st.subheader("3. Retrieval Settings")
        embedding_label = st.selectbox(
            "Embedding model",
            options=list(EMBEDDING_MODELS.keys()),
            index=0,
        )
        embedding_model = EMBEDDING_MODELS[embedding_label]
        chunk_size = st.slider("Chunk size (tokens)", min_value=200, max_value=1000, value=500, step=50)
        chunk_overlap = st.slider("Chunk overlap (tokens)", min_value=0, max_value=200, value=75, step=25)
        if chunk_overlap >= chunk_size:
            chunk_overlap = max(0, chunk_size - 50)
        top_k = st.slider("Top-K retrieved chunks", min_value=1, max_value=8, value=4)

        if st.button("Clear chat history", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    # ---------- Main Header ----------
    st.markdown("## DocuQuery — Ask Questions About Your PDF")
    st.markdown(
        "Answers are generated **strictly from your uploaded document**, with inline **page citations** "
        "and automatic abstention (`I don't know`) when the answer is missing."
    )

    # ---------- Determine active PDF ----------
    pdf_bytes: bytes | None = None
    source_name: str | None = None
    if uploaded_file is not None:
        st.session_state.use_sample = False
        pdf_bytes = uploaded_file.getvalue()
        source_name = uploaded_file.name
    elif st.session_state.use_sample and SAMPLE_PDF_PATH.exists():
        pdf_bytes = SAMPLE_PDF_PATH.read_bytes()
        source_name = SAMPLE_PDF_PATH.name

    if pdf_bytes is None or source_name is None:
        st.info(
            "Upload a PDF in the sidebar — or click **Load sample RAG guide (14 pp.)** — to start chatting."
        )
        cols = st.columns(3)
        cols[0].metric("Default chunking", "500 tokens", "75 overlap")
        cols[1].metric("Vector store", "FAISS", "Cosine similarity")
        cols[2].metric("LLM backends", "4 providers", "Groq · Gemini · OpenAI · Ollama")
        return

    # ---------- Build / fetch cached RAG index ----------
    pdf_hash = hashlib.sha256(pdf_bytes).hexdigest()[:16]
    with st.spinner(f"Indexing **{source_name}** with `{embedding_model.split('/')[-1]}`..."):
        try:
            pipeline = _build_cached_pipeline(
                pdf_hash=pdf_hash,
                pdf_bytes=pdf_bytes,
                source_name=source_name,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                embedding_model=embedding_model,
                top_k=top_k,
            )
        except Exception as exc:
            st.error(f"Could not index PDF: {exc}")
            return

    ingestion: PDFIngestionResult = pipeline.ingestion
    if ingestion.looks_scanned:
        st.warning(
            f"**{source_name}** appears to contain scanned images or very little selectable text "
            f"({len(ingestion.empty_pages)}/{ingestion.total_pages} pages empty). "
            "Results may be incomplete until OCR is enabled."
        )

    # Stats bar (wraps cleanly on narrow viewports without truncation)
    st.markdown(
        f"""
        <div class="stats-bar">
          <div class="stat-pill">Document: <b>{source_name}</b></div>
          <div class="stat-pill">Pages indexed: <b>{len(ingestion.documents)} / {ingestion.total_pages}</b></div>
          <div class="stat-pill">Chunks: <b>{len(pipeline.chunks)}</b></div>
          <div class="stat-pill">Index time: <b>{pipeline.index_time_s:.2f} s</b></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Quick suggested prompts when using sample PDF and chat is empty
    if st.session_state.use_sample and not st.session_state.messages:
        st.markdown("**Try a sample question:**")
        for i, q in enumerate(SAMPLE_QUESTIONS):
            if st.button(q, key=f"sample_q_{i}", use_container_width=True):
                st.session_state.pending_question = q
                st.rerun()

    st.divider()

    # ---------- Render chat history ----------
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                _render_sources(
                    pages=msg.get("source_pages", []),
                    chunks=msg.get("chunks", []),
                    abstained=msg.get("abstained", False),
                    retrieval_only=msg.get("retrieval_only", False),
                    retrieval_ms=msg.get("retrieval_ms", 0.0),
                    generation_ms=msg.get("generation_ms", 0.0),
                )

    # ---------- Chat input ----------
    user_question = st.chat_input("Ask a question about the document...")
    if st.session_state.pending_question:
        user_question = st.session_state.pending_question
        st.session_state.pending_question = None

    if not user_question:
        return

    st.session_state.messages.append({"role": "user", "content": user_question})
    with st.chat_message("user"):
        st.markdown(user_question)

    with st.chat_message("assistant"):
        if retrieval_only:
            chunks, retrieval_ms = pipeline.retrieve(user_question, top_k=top_k)
            max_score = max((c.score for c in chunks), default=0.0)
            abstained = not chunks or max_score < pipeline.rag_config.min_similarity
            if abstained:
                answer = (
                    "No retrieved excerpts cleared the minimum similarity threshold "
                    f"(`{pipeline.rag_config.min_similarity:.2f}`). This question looks out of scope."
                )
                pages: list[int] = []
            else:
                pages = sorted({c.page for c in chunks})
                answer = (
                    "Showing the top matching excerpts without calling an LLM "
                    f"({format_source_pages(pages)}). Add an API key or switch to Ollama in the sidebar "
                    "for synthesized answers."
                )
            serialized = _serialize_chunks(chunks)
            st.markdown(answer)
            _render_sources(
                pages=pages,
                chunks=serialized,
                abstained=abstained,
                retrieval_only=True,
                retrieval_ms=retrieval_ms,
                generation_ms=0.0,
            )
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": answer,
                    "source_pages": pages,
                    "chunks": serialized,
                    "abstained": abstained,
                    "retrieval_only": True,
                    "retrieval_ms": retrieval_ms,
                    "generation_ms": 0.0,
                }
            )
        else:
            llm_config = LLMConfig(
                provider=provider,  # type: ignore[arg-type]
                model=model_name,
                api_key=api_key or None,
                base_url=base_url if provider == "ollama" else None,
            )
            with st.spinner("Searching document and generating grounded answer..."):
                try:
                    response = pipeline.ask(
                        user_question,
                        llm_config=llm_config,
                        top_k=top_k,
                    )
                except LLMConfigurationError as exc:
                    st.error(str(exc))
                    return
                except Exception as exc:
                    st.error(
                        f"Generation failed ({provider}): {exc}\n\n"
                        "Tip: Enable **Retrieval-only preview** in the sidebar to inspect retrieved chunks offline."
                    )
                    return

            serialized = _serialize_chunks(response.chunks)
            st.markdown(response.answer)
            _render_sources(
                pages=response.source_pages,
                chunks=serialized,
                abstained=response.abstained,
                retrieval_only=False,
                retrieval_ms=response.retrieval_ms,
                generation_ms=response.generation_ms,
            )
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": response.answer,
                    "source_pages": response.source_pages,
                    "chunks": serialized,
                    "abstained": response.abstained,
                    "retrieval_only": False,
                    "retrieval_ms": response.retrieval_ms,
                    "generation_ms": response.generation_ms,
                }
            )


if __name__ == "__main__":
    main()
