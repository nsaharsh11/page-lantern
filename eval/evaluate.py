"""Quantitative evaluation script for Page Lantern retrieval and optional LLM answers."""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from docuquery.config import LLMConfig, RAGConfig, recommended_min_similarity  # noqa: E402
from docuquery.ingestion import load_pdf_path  # noqa: E402
from docuquery.llm import create_chat_model  # noqa: E402
from docuquery.rag_chain import RAGPipeline, is_abstention  # noqa: E402

DEFAULT_PDF = ROOT_DIR / "sample_docs" / "rag_technical_guide.pdf"
DEFAULT_DATASET = ROOT_DIR / "eval" / "qa_dataset.json"


@dataclass
class RetrievalSummary:
    num_answerable: int
    num_unanswerable: int
    num_chunks: int
    chunk_size: int
    chunk_overlap: int
    embedding_model: str
    index_time_s: float
    avg_retrieval_ms: float
    hit_at_1: float
    hit_at_3: float
    hit_at_5: float
    mrr_at_5: float
    avg_top1_score_answerable: float
    avg_top1_score_oos: float
    oos_rejection_rate: float


def compute_token_f1(prediction: str, reference: str) -> float:
    """Compute bag-of-words token F1 score between generated and reference answers."""
    pred_tokens = re.findall(r"[a-z0-9]+", prediction.lower())
    ref_tokens = re.findall(r"[a-z0-9]+", reference.lower())
    if not pred_tokens or not ref_tokens:
        return 0.0
    common = sum((Counter(pred_tokens) & Counter(ref_tokens)).values())
    if common == 0:
        return 0.0
    precision = common / len(pred_tokens)
    recall = common / len(ref_tokens)
    return 2 * precision * recall / (precision + recall)


def compute_term_recall(prediction: str, key_terms: list[str]) -> float:
    """Fraction of required key terms appearing in prediction (case-insensitive)."""
    if not key_terms:
        return 1.0
    lowered = prediction.lower()
    hits = sum(1 for term in key_terms if term.lower() in lowered)
    return hits / len(key_terms)


def evaluate_retrieval(
    pdf_path: Path,
    dataset: list[dict[str, Any]],
    chunk_size: int = 500,
    chunk_overlap: int = 75,
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
    min_similarity: float | None = None,
) -> tuple[RetrievalSummary, list[dict[str, Any]], RAGPipeline]:
    """Run deterministic retrieval benchmark and return summary + per-question rows."""
    ingestion = load_pdf_path(pdf_path)
    if min_similarity is None:
        min_similarity = recommended_min_similarity(embedding_model)
    cfg = RAGConfig(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        top_k=5,
        embedding_model=embedding_model,
        min_similarity=min_similarity,
    )
    pipeline = RAGPipeline.from_ingestion(ingestion, cfg)

    answerable_rows = []
    oos_rows = []
    all_details: list[dict[str, Any]] = []
    latencies: list[float] = []

    hit1 = hit3 = hit5 = 0
    rr_sum = 0.0
    oos_rejected = 0

    for item in dataset:
        question = item["question"]
        expected_pages = set(item["expected_pages"])
        answerable = bool(item.get("answerable", bool(expected_pages)))

        chunks, latency_ms = pipeline.retrieve(question, top_k=5)
        latencies.append(latency_ms)
        retrieved_pages = [c.page for c in chunks]
        top1_score = chunks[0].score if chunks else 0.0

        row: dict[str, Any] = {
            "id": item["id"],
            "category": item.get("category", "general"),
            "answerable": answerable,
            "expected_pages": sorted(expected_pages),
            "retrieved_pages": retrieved_pages,
            "top1_score": round(top1_score, 4),
            "retrieval_ms": round(latency_ms, 2),
        }

        if answerable:
            answerable_rows.append(row)
            first_rank = None
            for rank, page in enumerate(retrieved_pages, start=1):
                if page in expected_pages:
                    first_rank = rank
                    break
            row["first_hit_rank"] = first_rank
            if first_rank == 1:
                hit1 += 1
            if first_rank is not None and first_rank <= 3:
                hit3 += 1
            if first_rank is not None and first_rank <= 5:
                hit5 += 1
                rr_sum += 1.0 / first_rank
        else:
            oos_rows.append(row)
            rejected = top1_score < min_similarity
            row["rejected_by_threshold"] = rejected
            if rejected:
                oos_rejected += 1

        all_details.append(row)

    n_ans = len(answerable_rows)
    n_oos = len(oos_rows)

    summary = RetrievalSummary(
        num_answerable=n_ans,
        num_unanswerable=n_oos,
        num_chunks=len(pipeline.chunks),
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        embedding_model=embedding_model,
        index_time_s=round(pipeline.index_time_s, 3),
        avg_retrieval_ms=round(sum(latencies) / max(len(latencies), 1), 2),
        hit_at_1=round(hit1 / max(n_ans, 1), 4),
        hit_at_3=round(hit3 / max(n_ans, 1), 4),
        hit_at_5=round(hit5 / max(n_ans, 1), 4),
        mrr_at_5=round(rr_sum / max(n_ans, 1), 4),
        avg_top1_score_answerable=round(
            sum(r["top1_score"] for r in answerable_rows) / max(n_ans, 1), 4
        ),
        avg_top1_score_oos=round(
            sum(r["top1_score"] for r in oos_rows) / max(n_oos, 1), 4
        ),
        oos_rejection_rate=round(oos_rejected / max(n_oos, 1), 4),
    )
    return summary, all_details, pipeline


def evaluate_generation(
    pipeline: RAGPipeline,
    dataset: list[dict[str, Any]],
    provider: str,
    model: str | None = None,
    top_k: int = 4,
) -> dict[str, Any]:
    """Run end-to-end LLM answer quality & abstention evaluation (requires API key or Ollama)."""
    llm_cfg = LLMConfig(provider=provider, model=model)  # type: ignore[arg-type]
    llm = create_chat_model(llm_cfg)

    f1_scores: list[float] = []
    term_recalls: list[float] = []
    citation_hits = 0
    oos_correct = 0
    oos_total = 0
    ans_total = 0
    gen_latencies: list[float] = []

    for item in dataset:
        resp = pipeline.ask(item["question"], llm=llm, top_k=top_k)
        gen_latencies.append(resp.generation_ms)
        answerable = bool(item.get("answerable", bool(item["expected_pages"])))

        if answerable:
            ans_total += 1
            f1_scores.append(compute_token_f1(resp.answer, item["reference_answer"]))
            term_recalls.append(compute_term_recall(resp.answer, item.get("key_terms", [])))
            if resp.source_pages:
                citation_hits += 1
        else:
            oos_total += 1
            if resp.abstained or is_abstention(resp.answer):
                oos_correct += 1

        # Gentle pacing to avoid free-tier burst limits
        time.sleep(0.15)

    return {
        "provider": provider,
        "model": llm_cfg.resolved_model(),
        "top_k": top_k,
        "avg_token_f1": round(sum(f1_scores) / max(len(f1_scores), 1), 4),
        "avg_key_term_recall": round(sum(term_recalls) / max(len(term_recalls), 1), 4),
        "citation_presence_rate": round(citation_hits / max(ans_total, 1), 4),
        "oos_abstention_accuracy": round(oos_correct / max(oos_total, 1), 4),
        "avg_generation_ms": round(sum(gen_latencies) / max(len(gen_latencies), 1), 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Page Lantern retrieval and answer quality.")
    parser.add_argument("--pdf", type=Path, default=DEFAULT_PDF)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--chunk-size", type=int, default=500)
    parser.add_argument("--chunk-overlap", type=int, default=75)
    parser.add_argument(
        "--embedding-model",
        type=str,
        default="sentence-transformers/all-MiniLM-L6-v2",
    )
    parser.add_argument("--min-similarity", type=float, help="Override the embedding model threshold.")
    parser.add_argument("--with-llm", action="store_true", help="Also evaluate LLM answers.")
    parser.add_argument("--provider", type=str, default="groq")
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    dataset = json.loads(args.dataset.read_text(encoding="utf-8"))
    summary, details, pipeline = evaluate_retrieval(
        pdf_path=args.pdf,
        dataset=dataset,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        embedding_model=args.embedding_model,
        min_similarity=args.min_similarity,
    )

    payload: dict[str, Any] = {
        "retrieval": asdict(summary),
        "generation": None,
        "details": details,
    }

    print("\n=== Retrieval Evaluation Summary ===")
    print(f"Document:            {args.pdf.name} ({summary.num_chunks} chunks)")
    print(f"Config:              chunk_size={summary.chunk_size}, overlap={summary.chunk_overlap}")
    print(f"Embedding model:     {summary.embedding_model}")
    print(f"Questions:           {summary.num_answerable} answerable, {summary.num_unanswerable} out-of-scope")
    print(f"Hit@1:               {summary.hit_at_1 * 100:.1f}%")
    print(f"Hit@3:               {summary.hit_at_3 * 100:.1f}%")
    print(f"Hit@5:               {summary.hit_at_5 * 100:.1f}%")
    print(f"MRR@5:               {summary.mrr_at_5:.4f}")
    print(f"Avg top-1 (in-scope):{summary.avg_top1_score_answerable:.4f}")
    print(f"Avg top-1 (OOS):     {summary.avg_top1_score_oos:.4f}")
    print(f"OOS threshold reject:{summary.oos_rejection_rate * 100:.1f}% (min_sim={pipeline.rag_config.min_similarity})")
    print(f"Avg retrieval time:  {summary.avg_retrieval_ms:.2f} ms")
    print(f"Index build time:    {summary.index_time_s:.2f} s")

    if args.with_llm:
        gen_summary = evaluate_generation(
            pipeline=pipeline,
            dataset=dataset,
            provider=args.provider,
            model=args.model,
        )
        payload["generation"] = gen_summary
        print("\n=== Generation Evaluation Summary ===")
        print(json.dumps(gen_summary, indent=2))

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nSaved evaluation report to {args.output}")


if __name__ == "__main__":
    main()
