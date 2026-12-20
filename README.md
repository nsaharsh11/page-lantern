# Page Lantern

Upload a text-based PDF, ask a question, and inspect the passages behind the answer. Page Lantern uses Streamlit, Sentence Transformers, and FAISS. It can generate answers with Groq, Gemini, OpenAI, or a local Ollama model.

## Run locally

From the repository root, create a Python 3.11 virtual environment and activate it.

```text
python -m venv .venv
```

- PowerShell: `.venv\Scripts\Activate.ps1`
- macOS and Linux: `source .venv/bin/activate`

```sh
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open [localhost:8501](http://localhost:8501). Upload a PDF or select **Use the sample PDF**. The first run downloads the tokenizer and embedding model. **Show excerpts only** works without an API key after those downloads.

To generate answers, enter a provider key in the sidebar or copy `.env.example` to `.env` and set the corresponding key. For Ollama, start your local server and pull the model selected in the sidebar. Cloud providers receive your question and the retrieved excerpts.

### Docker

```sh
docker build -t page-lantern .
docker run --rm -p 8501:8501 page-lantern
```

Pass `--env-file .env` before the image name to use settings from a local `.env` file. With Docker, set `OLLAMA_BASE_URL` to an address reachable from the container if Ollama runs on the host.

## How retrieval works

The app extracts text with pypdf and keeps the PDF page number on every chunk. It embeds the chunks locally and looks up the nearest matches in an in-memory FAISS index. If the top score falls below the cutoff for the selected embedding model, the app skips generation. For generated answers, it checks that the model's page references match retrieved pages. Check the excerpts to see whether they support a claim.

Scanned PDFs need an OCR text layer. Complex tables and multi-column layouts can lose their reading order. Each question is searched on its own, so include the relevant term or topic in follow-ups.

## Tests and benchmarks

```sh
python -m pip install -r requirements-dev.txt
python -m pytest -q
python eval/evaluate.py --chunk-size 500 --chunk-overlap 75
python eval/compare.py
```

The included benchmark has 35 answerable questions and five out-of-scope questions based on a 14-page [sample guide](sample_docs/rag_technical_guide.pdf). In the [saved retrieval results](eval/results.json), the default MiniLM settings found a reference page at rank one for 32 of 35 answerable questions and within the first three hits for all 35. The similarity cutoff rejected four of the five out-of-scope questions. The benchmark measures retrieval on this sample. It takes a separate run to score generated answers.

```sh
python eval/evaluate.py --with-llm --provider groq --output eval/llm_report.json
```

## License

[MIT](LICENSE)
