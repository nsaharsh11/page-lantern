"""Run reproducible chunk-size and embedding-model comparisons and render README charts."""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
EVAL_DIR = ROOT_DIR / "eval"
ASSETS_DIR = ROOT_DIR / "assets"
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

from evaluate import DEFAULT_DATASET, DEFAULT_PDF, evaluate_retrieval  # noqa: E402
ROOT_SRC = ROOT_DIR / "src"
if str(ROOT_SRC) not in sys.path:
    sys.path.insert(0, str(ROOT_SRC))
from docuquery.config import recommended_min_similarity  # noqa: E402
from docuquery.embeddings import get_embedding_model  # noqa: E402

CHUNK_CONFIGS = [
    (250, 50),
    (500, 75),
    (1000, 150),
]

EMBEDDING_CANDIDATES = [
    "sentence-transformers/all-MiniLM-L6-v2",
    "BAAI/bge-small-en-v1.5",
    "sentence-transformers/multi-qa-MiniLM-L6-cos-v1",
]


def short_model_name(full_name: str) -> str:
    return full_name.split("/")[-1]


def plot_comparisons(chunk_results: list[dict], embed_results: list[dict], out_path: Path) -> None:
    """Create a clean two-panel comparison chart for the README."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.8,
        }
    )

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8), dpi=160)
    fig.patch.set_facecolor("white")

    colors = ["#2563EB", "#0EA5E9", "#10B981", "#6366F1"]
    metrics = [
        ("hit_at_1", "Hit@1"),
        ("hit_at_3", "Hit@3"),
        ("hit_at_5", "Hit@5"),
        ("mrr_at_5", "MRR@5"),
    ]

    # Left panel: Chunk Size Comparison
    ax = axes[0]
    labels = [f"{r['chunk_size']} tok\n({r['num_chunks']} chunks)" for r in chunk_results]
    x = np.arange(len(labels))
    width = 0.19
    for i, (key, display) in enumerate(metrics):
        vals = [r[key] * 100 for r in chunk_results]
        bars = ax.bar(x + (i - 1.5) * width, vals, width, label=display, color=colors[i])
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 1.0,
                f"{h:.0f}",
                ha="center",
                va="bottom",
                fontsize=7.2,
                color="#334155",
            )
    ax.set_title("Chunk Size Comparison (all-MiniLM-L6-v2)", fontsize=11.5, fontweight="bold", pad=10, color="#0F172A")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9, color="#334155")
    ax.set_ylabel("Score (%)", fontsize=9.5, color="#334155")
    ax.set_ylim(0, 112)
    ax.grid(axis="y", linestyle="--", alpha=0.45, color="#CBD5E1")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Right panel: Embedding Model Comparison
    ax = axes[1]
    labels = [short_model_name(r["embedding_model"]) for r in embed_results]
    x = np.arange(len(labels))
    for i, (key, display) in enumerate(metrics):
        vals = [r[key] * 100 for r in embed_results]
        bars = ax.bar(x + (i - 1.5) * width, vals, width, label=display, color=colors[i])
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 1.0,
                f"{h:.0f}",
                ha="center",
                va="bottom",
                fontsize=7.2,
                color="#334155",
            )
    ax.set_title("Embedding Model Comparison (500 tok / 75 overlap)", fontsize=11.5, fontweight="bold", pad=10, color="#0F172A")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.4, color="#334155")
    ax.set_ylim(0, 112)
    ax.grid(axis="y", linestyle="--", alpha=0.45, color="#CBD5E1")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    handles, legend_labels = axes[1].get_legend_handles_labels()
    fig.legend(
        handles,
        legend_labels,
        loc="lower center",
        ncol=4,
        frameon=True,
        facecolor="white",
        edgecolor="#E2E8F0",
        fontsize=9,
        bbox_to_anchor=(0.5, 0.01),
    )

    fig.suptitle(
        "Page Lantern Retrieval Benchmark — 35 Answerable Questions (14-page RAG Guide)",
        fontsize=12.5,
        fontweight="bold",
        color="#0F172A",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0.08, 1, 0.93])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    dataset = json.loads(DEFAULT_DATASET.read_text(encoding="utf-8"))

    # Warm up cached models so index_time_s reflects encoding/FAISS time rather than download time
    print("Warming up cached embedding models...")
    for model_name in EMBEDDING_CANDIDATES:
        get_embedding_model(model_name)

    print("Running chunk size comparison...")
    chunk_results: list[dict] = []
    for chunk_size, overlap in CHUNK_CONFIGS:
        summary, _, _ = evaluate_retrieval(
            pdf_path=DEFAULT_PDF,
            dataset=dataset,
            chunk_size=chunk_size,
            chunk_overlap=overlap,
            embedding_model="sentence-transformers/all-MiniLM-L6-v2",
        )
        row = asdict(summary)
        chunk_results.append(row)
        print(
            f"  chunk={chunk_size}/{overlap} -> chunks={row['num_chunks']}, "
            f"Hit@1={row['hit_at_1']*100:.1f}%, Hit@3={row['hit_at_3']*100:.1f}%, "
            f"Hit@5={row['hit_at_5']*100:.1f}%, MRR@5={row['mrr_at_5']:.4f}"
        )

    print("\nRunning embedding model comparison...")
    embed_results: list[dict] = []
    for model_name in EMBEDDING_CANDIDATES:
        summary_fixed, _, _ = evaluate_retrieval(
            pdf_path=DEFAULT_PDF,
            dataset=dataset,
            chunk_size=500,
            chunk_overlap=75,
            embedding_model=model_name,
            min_similarity=0.15,
        )
        cal_thr = recommended_min_similarity(model_name)
        summary_cal, _, _ = evaluate_retrieval(
            pdf_path=DEFAULT_PDF,
            dataset=dataset,
            chunk_size=500,
            chunk_overlap=75,
            embedding_model=model_name,
            min_similarity=cal_thr,
        )
        row = asdict(summary_fixed)
        row["calibrated_threshold"] = cal_thr
        row["oos_rejection_rate_calibrated"] = summary_cal.oos_rejection_rate
        embed_results.append(row)
        print(
            f"  model={short_model_name(model_name)} -> "
            f"Hit@1={row['hit_at_1']*100:.1f}%, Hit@3={row['hit_at_3']*100:.1f}%, "
            f"Hit@5={row['hit_at_5']*100:.1f}%, MRR@5={row['mrr_at_5']:.4f}, "
            f"OOS@0.15={row['oos_rejection_rate']*100:.1f}%, "
            f"OOS@{cal_thr:.2f}={row['oos_rejection_rate_calibrated']*100:.1f}%, "
            f"index={row['index_time_s']:.2f}s, avg_ms={row['avg_retrieval_ms']:.1f}"
        )

    results = {
        "pdf": DEFAULT_PDF.name,
        "dataset": DEFAULT_DATASET.name,
        "num_answerable": chunk_results[0]["num_answerable"],
        "num_unanswerable": chunk_results[0]["num_unanswerable"],
        "min_similarity_threshold": 0.15,
        "chunk_size_comparison": chunk_results,
        "embedding_model_comparison": embed_results,
    }

    results_path = EVAL_DIR / "results.json"
    results_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    chart_path = ASSETS_DIR / "eval_comparison.png"
    plot_comparisons(chunk_results, embed_results, chart_path)

    print(f"\nSaved JSON results: {results_path}")
    print(f"Saved chart image:  {chart_path}")


if __name__ == "__main__":
    main()
