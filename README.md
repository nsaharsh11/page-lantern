# DocuQuery — Source-Grounded PDF Q&A Chatbot (RAG)

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-0.3-1C3C3C)
![Streamlit](https://img.shields.io/badge/Streamlit-UI-FF4B4B?logo=streamlit&logoColor=white)
![FAISS](https://img.shields.io/badge/Vector%20Store-FAISS-0467DF)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

Upload a PDF (textbook, research paper, or technical handbook) and ask questions grounded **strictly in the document**. Every answer cites exact **page numbers**, shows the retrieved evidence cards with cosine similarity scores, and abstains with `"I don't know based on the provided document."` when the answer isn't supported by the text.

> **Live Demo:** [Hugging Face Spaces Link *(replace after deploying)*](https://huggingface.co/spaces/<your-username>/<your-space-name>)

![DocuQuery interactive demo walkthrough](assets/demo.gif)

---

## Problem

Standalone LLMs struggle on private or specialized PDFs for three reasons:

1. **Knowledge cutoffs** — they haven't seen recent internal docs, syllabi, or newly published papers.
2. **Hallucinations** — they fabricate plausible-sounding numbers, quotes, and citations when unsure.
3. **No traceability** — standard chat interfaces cannot point a reader or reviewer to the exact page that backs a claim.

**DocuQuery** solves this with Retrieval-Augmented Generation (RAG): it separates document storage from language generation, retrieves the most relevant excerpts with FAISS, and constrains the LLM to answer *only* from those excerpts with explicit page citations.

---

## Architecture Diagram

```mermaid
flowchart LR
    subgraph Ingestion ["Offline Ingestion (per PDF)"]
        A["PDF Upload / Sample Guide"] --> B["pypdf Page Extractor<br/>(1-indexed pages + scan check)"]
        B --> C["Token-Aware Splitter<br/>(tiktoken: 500 tok, 75 overlap)"]
        C --> D["Sentence-Transformers<br/>(L2-normalized embeddings)"]
        D --> E["FAISS Flat Index<br/>(in-memory cosine search)"]
    end

    subgraph Inference ["Online Query Path"]
        Q["User Question"] --> QE["Query Embedding<br/>(same model)"]
        QE --> R["Top-K Retriever<br/>(K=4 + model threshold)"]
        E --> R
        R -->|"Below threshold"| ABS["Abstain:<br/>I don't know"]
        R -->|"Grounded excerpts"| P["Context-Only Prompt<br/>(strict rules + page tags)"]
        P --> LLM["LLM Backend<br/>(Groq / Gemini / OpenAI / Ollama)"]
        LLM --> OUT["Answer + Page Badges<br/>+ Expandable Evidence"]
    end
```

### How It Works

1. **Parse & detect scans:** Extracts text page by page with `pypdf`, preserving 1-indexed page numbers and flagging likely scanned PDFs.
2. **Token-aware chunking:** Splits pages using `RecursiveCharacterTextSplitter.from_tiktoken_encoder` (`cl100k_base`) into ~500-token chunks with 75-token overlap (15%).
3. **Embed & index:** Encodes chunks into L2-normalized dense vectors with `sentence-transformers` (default: `all-MiniLM-L6-v2`) and stores them in an exact in-memory **FAISS** index.
4. **Retrieve & threshold:** Fetches the top `K` (3–5, default 4) most similar chunks. Queries falling below the embedding model's calibrated cosine-similarity threshold short-circuit immediately to abstention.
5. **Grounded answer + citations:** Feeds retrieved excerpts to your chosen LLM (**Groq**, **Gemini**, **OpenAI**, or local **Ollama**) at `temperature=0.0`, displaying page badges (`p. 7`), latency metrics, and expandable evidence cards.

---

## Key Features

- **Multi-provider LLM support:** Switch between **Groq**, **Google Gemini**, **OpenAI**, and local **Ollama** in the sidebar.
- **Retrieval-only preview mode:** Test PDF ingestion, chunking, embeddings, and page citations with **zero API keys**.
- **Model-calibrated abstention thresholds:** Automatically adjusts cosine similarity cutoffs per embedding model (`0.15` for MiniLM, `0.55` for BGE-small, `0.22` for multi-qa-MiniLM).
- **Reproducible evaluation suite:** 40-question golden dataset (35 answerable + 5 out-of-scope), automated Hit@K / MRR benchmark, chunk-size and embedding-model comparisons, and optional LLM answer scoring.
- **Bundled sample PDF:** Includes an original 14-page *Practical Guide to RAG Systems* (`sample_docs/rag_technical_guide.pdf`) for instant demos.
- **Production-friendly packaging:** Lean CPU-only `Dockerfile` (non-root user, healthcheck) ready for local Docker or Hugging Face Spaces.

---

## Setup Instructions

### Option 1: Local Python (recommended: Python 3.11)

```bash
git clone https://github.com/<your-username>/<your-repo-name>.git
cd <your-repo-name>

python -m venv .venv
# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# macOS / Linux
# source .venv/bin/activate

# Install CPU-only PyTorch first to keep the install lean
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

# Configure your preferred API key (or skip and use Ollama / Retrieval-only preview)
cp .env.example .env

streamlit run app.py
```

Open `http://localhost:8501` in your browser.

### Option 2: Docker (one command to run)

```bash
docker build -t docuquery-rag .
docker run --rm -p 8501:8501 --env-file .env docuquery-rag
```

No `.env` yet? Run without `--env-file` to use **Retrieval-only preview** or enter an API key directly in the sidebar:

```bash
docker run --rm -p 8501:8501 docuquery-rag
```

### Option 3: Deploy on Hugging Face Spaces

1. Create a new Space on [huggingface.co/spaces](https://huggingface.co/spaces) and choose **Docker** (or **Streamlit**) SDK.
2. Push this repository to the Space remote.
3. Add your API key (`GROQ_API_KEY`, `GEMINI_API_KEY`, or `OPENAI_API_KEY`) under **Space Settings → Secrets**.
4. Once built, update the **Live Demo** link at the top of this README.

---

## Evaluation Results

DocuQuery includes a version-controlled benchmark in [`eval/`](eval/) built on the bundled 14-page sample handbook (`sample_docs/rag_technical_guide.pdf`) with **40 hand-crafted, paraphrased questions** (`eval/qa_dataset.json`):

- **35 answerable questions** spanning every page (fact lookups, comparisons, formulas, and conceptual questions)
- **5 out-of-scope questions** (sports, cooking, taxes, earnings, medical advice) to verify abstention

All retrieval numbers below were measured **locally on CPU** by running `python eval/compare.py` (exact output saved in [`eval/results.json`](eval/results.json)).

### Chunk Size Comparison (`sentence-transformers/all-MiniLM-L6-v2`)

| Chunk Size / Overlap | Chunks | Hit@1 | Hit@3 | Hit@5 | MRR@5 | Warm Index Time | OOS Reject @ 0.15 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 250 / 50 tokens | 28 | 88.6% | 100.0% | 100.0% | 0.9429 | 3.75 s | 60.0% (3/5) |
| **500 / 75 tokens (default)** | **14** | **91.4%** | **100.0%** | **100.0%** | **0.9571** | **1.45 s** | **80.0% (4/5)** |
| 1000 / 150 tokens | 14 | 91.4% | 100.0% | 100.0% | 0.9571 | 1.80 s | 80.0% (4/5) |

*Note:* Because each page in the sample guide is ~400–450 tokens, 500-token and 1000-token settings both produce one chunk per page (14 chunks) and yield identical retrieval metrics. On longer chapters or dense papers, 500 tokens prevents topic dilution compared to 1000 tokens.

### Embedding Model Comparison (`500` tokens / `75` overlap)

| Embedding Model (384d) | Hit@1 | Hit@3 | Hit@5 | MRR@5 | Avg Top-1 (In-Scope / OOS) | OOS Reject @ 0.15 | Calibrated Threshold | OOS Reject (Calibrated) | Warm Index Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`all-MiniLM-L6-v2` (default)** | **91.4%** | **100.0%** | **100.0%** | **0.9571** | 0.458 / 0.148 | **80.0%** | `0.15` | **80.0%** | **1.26 s** |
| `multi-qa-MiniLM-L6-cos-v1` | 88.6% | 97.1% | 97.1% | 0.9238 | 0.450 / 0.176 | 20.0% | `0.22` | **80.0%** | 2.03 s |
| `BAAI/bge-small-en-v1.5` | 85.7% | 97.1% | 97.1% | 0.9143 | 0.751 / 0.487 | 0.0% | `0.55` | **80.0%** | 3.99 s |

![DocuQuery chunk size and embedding model comparison chart](assets/eval_comparison.png)

> **Key engineering takeaway:** `BAAI/bge-small-en-v1.5` produces a compressed, higher cosine-similarity distribution (in-scope avg `0.751`, out-of-scope avg `0.487`) than `all-MiniLM-L6-v2` (`0.458` vs. `0.148`). A naive global threshold of `0.15` rejected **0%** of out-of-scope queries on BGE. Adding per-model calibrated thresholds (`MODEL_MIN_SIMILARITY` in `src/docuquery/config.py`) raised BGE and multi-qa rejection rates from `0%` / `20%` up to **`80%`**.

### Reproduce Benchmarks & Run LLM Answer Evaluation

```bash
# 1. Re-run retrieval + chunk-size + embedding comparisons (offline, CPU)
python eval/compare.py

# 2. Evaluate single config
python eval/evaluate.py --chunk-size 500 --chunk-overlap 75

# 3. Evaluate end-to-end LLM answer quality (Token F1, key-term recall, citation rate, abstention)
#    Requires an API key in .env or a running local Ollama model
python eval/evaluate.py --with-llm --provider groq --output eval/llm_report.json
```

*Honest note:* End-to-end LLM answer-quality scores (Token F1, key-term recall, citation rate, and LLM abstention accuracy) are **not pre-populated here** because no cloud API key or local Ollama model was configured in the build environment. Run step 3 above with your Groq/Gemini/OpenAI key or Ollama model to record your own verified generation metrics.

### Unit Tests

```bash
pytest -v tests
```

Covers config validation, cosine-similarity conversion math, token chunking & page metadata preservation, scanned-PDF detection, FAISS retrieval + grounded RAG pipeline (mocked LLM), abstention short-circuiting, citation formatting, and golden dataset integrity.

---

## Project Structure

```text
.
├── app.py                        # Streamlit UI (upload, citations, preview mode, settings)
├── src/docuquery/
│   ├── config.py                 # RAG/LLM configs, provider defaults, calibrated thresholds
│   ├── ingestion.py              # pypdf extraction, scan detection, tiktoken chunking
│   ├── embeddings.py             # Cached normalized Sentence-Transformers loader
│   ├── vectorstore.py            # FAISS builder & cosine-similarity scoring
│   ├── llm.py                    # Groq, Gemini, OpenAI, and Ollama factory
│   └── rag_chain.py              # Strict grounded prompt, abstention logic, RAGPipeline
├── eval/
│   ├── qa_dataset.json           # 40 golden Q&A pairs (35 answerable + 5 out-of-scope)
│   ├── evaluate.py               # Retrieval & optional LLM answer evaluator
│   ├── compare.py                # Chunk-size / embedding sweep + chart generator
│   └── results.json              # Saved measured benchmark outputs
├── sample_docs/
│   └── rag_technical_guide.pdf   # Original 14-page demo & eval PDF
├── scripts/
│   ├── generate_sample_pdf.py    # Rebuilds the sample PDF via ReportLab
│   └── generate_demo_gif.py      # Builds the README demo walkthrough GIF
├── assets/
│   ├── eval_comparison.png       # Generated benchmark comparison chart
│   └── demo.gif                  # README demo GIF
├── tests/
│   └── test_pipeline.py          # Pytest unit test suite
├── .streamlit/config.toml        # UI theme & server defaults
├── Dockerfile                    # Lean CPU-only Docker image
├── .dockerignore
├── .env.example
├── requirements.txt
├── requirements-dev.txt
└── LICENSE                       # MIT
```

---

## Limitations & Future Work

| Current Limitation | Impact | Planned Improvement |
| :--- | :--- | :--- |
| **Scanned image PDFs** | `pypdf` extracts little or no text from rasterized scans (app warns when detected). | Add OCR fallback using **Tesseract** or **Docling** when pages yield < 60 chars. |
| **Complex tables & charts** | Plain text extraction flattens multi-column tables and drops embedded figures. | Use layout-aware parsing (**Unstructured** / **Docling** / VLM table-to-Markdown). |
| **Multi-column academic papers** | Naive extraction can interleave left/right columns on IEEE/ACM layouts. | Switch to block-ordered extraction via **PyMuPDF (`fitz`)** with reading-order sorting. |
| **Exact codes & rare identifiers** | Dense-only search can miss SKUs, error codes (`ERR_SSL_409`), or drug dosages. | Add **hybrid BM25 + FAISS** retrieval merged via Reciprocal Rank Fusion (`k=60`) + cross-encoder reranking. |
| **Single-turn retrieval** | Follow-ups like *"explain that formula"* embed poorly without chat context. | Add a lightweight **query-rewriting step** to turn follow-ups into standalone queries. |
| **Evaluation scope** | Current benchmark uses one clean 14-page digital PDF (40 Q&A pairs). | Add an unseen real-world PDF (e.g., academic paper) to prevent hyperparameter overfitting. |

---

## License

Released under the [MIT License](LICENSE).
