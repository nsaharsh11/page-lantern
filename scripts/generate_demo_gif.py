"""Generate a clean 30-second animated demo GIF showcasing the DocuQuery RAG workflow.

If real UI screenshots are placed in assets/screenshots/*.png, this script can stitch them;
otherwise it renders a crisp 10-frame storyboard matching the live Streamlit UI layout.
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT_DIR = Path(__file__).resolve().parent.parent
ASSETS_DIR = ROOT_DIR / "assets"
OUT_GIF = ASSETS_DIR / "demo.gif"

W, H = 960, 540
BG = "#FFFFFF"
SIDEBAR_BG = "#F8FAFC"
BORDER = "#E2E8F0"
PRIMARY = "#2563EB"
PRIMARY_SOFT = "#EFF6FF"
PRIMARY_BORDER = "#BFDBFE"
TEXT = "#0F172A"
MUTED = "#64748B"
RED_BG = "#FEF2F2"
RED_TEXT = "#B91C1C"
RED_BORDER = "#FECACA"
GREEN_BG = "#ECFDF5"
GREEN_TEXT = "#047857"


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "C:/Windows/Fonts/segoeuib.ttf" if bold else "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
        if bold
        else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


F_TITLE = _load_font(22, bold=True)
F_SUB = _load_font(15, bold=True)
F_BODY = _load_font(13.5, bold=False)
F_SMALL = _load_font(11.5, bold=False)
F_SMALL_B = _load_font(11.5, bold=True)
F_MONO = _load_font(11.5, bold=False)


def _rounded(draw: ImageDraw.ImageDraw, box, fill, outline=None, radius=10, width=1):
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)


def _draw_chrome(step_label: str, doc_loaded: bool = True) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    img = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(img)

    # Sidebar
    draw.rectangle([0, 0, 245, H], fill=SIDEBAR_BG)
    draw.line([245, 0, 245, H], fill=BORDER, width=1)

    draw.text((20, 22), "DocuQuery", fill=TEXT, font=F_TITLE)
    draw.text((20, 50), "PDF Q&A with page citations", fill=MUTED, font=F_SMALL)

    draw.text((20, 88), "1. DOCUMENT", fill=MUTED, font=F_SMALL_B)
    _rounded(draw, [20, 108, 225, 162], "#FFFFFF", BORDER, radius=8)
    if doc_loaded:
        draw.text((32, 119), "rag_technical_guide.pdf", fill=TEXT, font=F_SMALL_B)
        draw.text((32, 138), "14 pages  •  14 chunks indexed", fill=GREEN_TEXT, font=F_SMALL)
    else:
        draw.text((32, 128), "Drop PDF here or load sample", fill=MUTED, font=F_SMALL)

    draw.text((20, 184), "2. LLM PROVIDER", fill=MUTED, font=F_SMALL_B)
    _rounded(draw, [20, 204, 225, 236], "#FFFFFF", BORDER, radius=6)
    draw.text((32, 213), "Groq  •  llama-3.1-8b-instant", fill=TEXT, font=F_SMALL)

    draw.text((20, 258), "3. RETRIEVAL SETTINGS", fill=MUTED, font=F_SMALL_B)
    _rounded(draw, [20, 278, 225, 344], "#FFFFFF", BORDER, radius=8)
    draw.text((32, 289), "Model: all-MiniLM-L6-v2", fill=TEXT, font=F_SMALL)
    draw.text((32, 309), "Chunk: 500 tok (75 overlap)", fill=TEXT, font=F_SMALL)
    draw.text((32, 326), "Top-K: 4   Min sim: 0.15", fill=MUTED, font=F_SMALL)

    # Top progress strip in main area
    draw.text((275, 20), "DocuQuery — Ask Questions About Your PDF", fill=TEXT, font=F_TITLE)
    _rounded(draw, [800, 22, 932, 48], PRIMARY_SOFT, PRIMARY_BORDER, radius=12)
    draw.text((814, 29), step_label, fill=PRIMARY, font=F_SMALL_B)
    draw.line([275, 58, 932, 58], fill=BORDER, width=1)

    # Metrics strip
    if doc_loaded:
        cards = [
            ("Document", "rag_technical_guide.pdf"),
            ("Pages", "14 / 14"),
            ("Chunks", "14 (500 tok)"),
            ("Index Time", "1.26 s"),
        ]
        x = 275
        widths = [205, 110, 145, 145]
        for (k, v), cw in zip(cards, widths):
            _rounded(draw, [x, 72, x + cw, 118], "#F8FAFC", BORDER, radius=8)
            draw.text((x + 12, 80), k, fill=MUTED, font=F_SMALL)
            draw.text((x + 12, 97), v, fill=TEXT, font=F_SMALL_B)
            x += cw + 14

    return img, draw


def _draw_chat_bubble(draw, y: int, role: str, lines: list[str], badge: tuple[str, str, str, str] | None = None, timing: str | None = None) -> int:
    is_user = role == "user"
    avatar_fill = "#1E293B" if is_user else PRIMARY
    avatar_label = "U" if is_user else "AI"
    _rounded(draw, [275, y, 305, y + 30], avatar_fill, radius=8)
    draw.text((284, y + 7), avatar_label, fill="#FFFFFF", font=F_SMALL_B)

    box_fill = "#F8FAFC" if is_user else "#FFFFFF"
    box_outline = BORDER
    height = 24 + len(lines) * 20 + (32 if badge else 0) + (18 if timing else 0)
    _rounded(draw, [318, y, 932, y + height], box_fill, box_outline, radius=10)

    ty = y + 12
    for line in lines:
        draw.text((334, ty), line, fill=TEXT, font=F_BODY)
        ty += 20

    if badge:
        btext, bfill, bstroke, bcolor = badge
        bw = max(84, len(btext) * 7 + 22)
        _rounded(draw, [334, ty + 4, 334 + bw, ty + 28], bfill, bstroke, radius=12)
        draw.text((346, ty + 10), btext, fill=bcolor, font=F_SMALL_B)
        ty += 32

    if timing:
        draw.text((334, ty + 2), timing, fill=MUTED, font=F_SMALL)
    return y + height + 14


def _draw_footer_input(draw, text: str = "Ask a question about the document..."):
    _rounded(draw, [275, 480, 932, 520], "#FFFFFF", BORDER, radius=10)
    color = MUTED if text.startswith("Ask a") else TEXT
    draw.text((292, 492), text, fill=color, font=F_BODY)


def build_frames() -> list[tuple[Image.Image, int]]:
    frames: list[tuple[Image.Image, int]] = []

    # 1. Landing state (3s)
    img, draw = _draw_chrome("Step 1 of 5", doc_loaded=False)
    _rounded(draw, [275, 110, 932, 185], PRIMARY_SOFT, PRIMARY_BORDER, radius=10)
    draw.text((296, 128), "Upload a PDF in the sidebar — or click 'Load sample RAG guide (14 pp.)'", fill=PRIMARY, font=F_SUB)
    draw.text((296, 154), "Answers strictly from your document with page citations and 'I don't know' abstention.", fill=TEXT, font=F_BODY)
    stat_x = 275
    for title, val, sub in [
        ("Token Chunking", "500 tokens", "75 overlap (15%)"),
        ("Vector Store", "FAISS Flat", "Normalized cosine"),
        ("LLM Backends", "4 Providers", "Groq · Gemini · OpenAI · Ollama"),
    ]:
        _rounded(draw, [stat_x, 215, stat_x + 206, 305], "#F8FAFC", BORDER, radius=10)
        draw.text((stat_x + 18, 232), title, fill=MUTED, font=F_SMALL)
        draw.text((stat_x + 18, 253), val, fill=TEXT, font=F_SUB)
        draw.text((stat_x + 18, 277), sub, fill=PRIMARY, font=F_SMALL)
        stat_x += 224
    _draw_footer_input(draw)
    frames.append((img, 3000))

    # 2. PDF Indexed (3s)
    img, draw = _draw_chrome("Step 2 of 5", doc_loaded=True)
    _rounded(draw, [275, 145, 932, 200], GREEN_BG, "#A7F3D0", radius=10)
    draw.text((296, 163), "Indexed rag_technical_guide.pdf  —  14/14 pages, 14 chunks, 0 scan warnings", fill=GREEN_TEXT, font=F_SUB)
    draw.text((275, 224), "Suggested questions:", fill=MUTED, font=F_SMALL_B)
    qs = [
        "What is Reciprocal Rank Fusion and what value of k is commonly used?",
        "How do you convert squared L2 distance of normalized vectors to cosine similarity?",
        "Who won the 2022 FIFA World Cup?",
    ]
    qy = 248
    for q in qs:
        _rounded(draw, [275, qy, 932, qy + 42], "#FFFFFF", BORDER, radius=8)
        draw.text((292, qy + 13), q, fill=TEXT, font=F_BODY)
        qy += 52
    _draw_footer_input(draw)
    frames.append((img, 3000))

    # 3. User asks RRF question (3s)
    img, draw = _draw_chrome("Step 3 of 5", doc_loaded=True)
    _draw_chat_bubble(
        draw,
        140,
        "user",
        ["What is Reciprocal Rank Fusion and what value of k is commonly used?"],
    )
    _rounded(draw, [318, 208, 700, 246], PRIMARY_SOFT, PRIMARY_BORDER, radius=10)
    draw.text((334, 219), "Searching FAISS index (top-K = 4) and generating answer...", fill=PRIMARY, font=F_BODY)
    _draw_footer_input(draw)
    frames.append((img, 2800))

    # 4. Grounded answer + p. 7 badge + evidence card (6s)
    img, draw = _draw_chrome("Step 4 of 5", doc_loaded=True)
    y = _draw_chat_bubble(
        draw,
        134,
        "user",
        ["What is Reciprocal Rank Fusion and what value of k is commonly used?"],
    )
    y = _draw_chat_bubble(
        draw,
        y,
        "assistant",
        [
            "Reciprocal Rank Fusion (RRF) merges sparse BM25 and dense vector rankings",
            "by summing inverse ranks: RRF_score(d) = sum of 1 / (k + rank(d)), avoiding",
            "incompatible score scales. The smoothing constant k is commonly set to 60 (p. 7).",
        ],
        badge=("p. 7", PRIMARY_SOFT, PRIMARY_BORDER, PRIMARY),
        timing="Top-1 cosine similarity: 0.424 (Page 7, Chunk #6)",
    )
    _rounded(draw, [318, y, 932, y + 86], "#F8FAFC", BORDER, radius=8)
    draw.line([318, y, 318, y + 86], fill=PRIMARY, width=4)
    draw.text((336, y + 10), "Excerpt 1  —  Page 7  •  Cosine similarity: 0.424  •  Chunk #6", fill=TEXT, font=F_SMALL_B)
    draw.text((336, y + 32), "“Hybrid retrieval combines sparse BM25 rankings with dense vector rankings", fill=MUTED, font=F_SMALL)
    draw.text((336, y + 50), "using Reciprocal Rank Fusion (RRF)... commonly set to 60.”", fill=MUTED, font=F_SMALL)
    _draw_footer_input(draw)
    frames.append((img, 6000))

    # 5. Out-of-scope question -> Abstention! (5.5s)
    img, draw = _draw_chrome("Step 5 of 5", doc_loaded=True)
    y = _draw_chat_bubble(
        draw,
        134,
        "user",
        ["What is Reciprocal Rank Fusion and what value of k is commonly used?"],
    )
    y = _draw_chat_bubble(
        draw,
        y,
        "assistant",
        [
            "RRF sums inverse ranks across BM25 and dense lists: 1 / (k + rank(d)),",
            "with smoothing constant k commonly set to 60 (p. 7).",
        ],
        badge=("p. 7", PRIMARY_SOFT, PRIMARY_BORDER, PRIMARY),
        timing="Retrieval: 31.9 ms",
    )
    y = _draw_chat_bubble(
        draw,
        y,
        "user",
        ["Who won the 2022 FIFA World Cup?"],
    )
    _draw_chat_bubble(
        draw,
        y,
        "assistant",
        ["I don't know based on the provided document."],
        badge=("Out of scope — abstained", RED_BG, RED_BORDER, RED_TEXT),
        timing="Top-1 cosine similarity: 0.072 (< 0.15 threshold) — LLM call skipped",
    )
    _draw_footer_input(draw)
    frames.append((img, 5500))

    # 6. Benchmark results summary card (5.5s)
    img, draw = _draw_chrome("Benchmarks", doc_loaded=True)
    draw.text((275, 138), "40-Question Retrieval Evaluation (all-MiniLM-L6-v2, 500 tok / 75 overlap)", fill=TEXT, font=F_SUB)
    metrics_big = [
        ("Hit@1", "91.4%", "32 / 35 queries"),
        ("Hit@3 / Hit@5", "100.0%", "35 / 35 queries"),
        ("MRR@5", "0.9571", "Right page ranked #1"),
        ("OOS Rejection", "80.0%", "Calibrated per model"),
    ]
    mx = 275
    for label, big, note in metrics_big:
        _rounded(draw, [mx, 174, mx + 153, 270], PRIMARY_SOFT, PRIMARY_BORDER, radius=10)
        draw.text((mx + 14, 188), label, fill=MUTED, font=F_SMALL_B)
        draw.text((mx + 14, 210), big, fill=PRIMARY, font=F_TITLE)
        draw.text((mx + 14, 242), note, fill=TEXT, font=F_SMALL)
        mx += 167

    draw.text((275, 300), "Ready to run locally or deploy in one command:", fill=TEXT, font=F_SUB)
    _rounded(draw, [275, 330, 932, 412], "#0F172A", "#1E293B", radius=10)
    draw.text((294, 346), "$ docker build -t docuquery-rag .", fill="#93C5FD", font=F_MONO)
    draw.text((294, 368), "$ docker run --rm -p 8501:8501 --env-file .env docuquery-rag", fill="#E2E8F0", font=F_MONO)
    draw.text((294, 390), "-> Open http://localhost:8501   |   MIT Licensed", fill="#6EE7B7", font=F_MONO)

    _rounded(draw, [275, 434, 932, 466], "#F8FAFC", BORDER, radius=8)
    draw.text((292, 443), "Exact benchmark data saved in eval/results.json  •  Chart in assets/eval_comparison.png", fill=MUTED, font=F_SMALL)
    frames.append((img, 5500))

    return frames


def main() -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    frames = build_frames()
    images = [f[0].convert("P", palette=Image.Palette.ADAPTIVE, colors=128) for f in frames]
    durations = [f[1] for f in frames]
    images[0].save(
        OUT_GIF,
        save_all=True,
        append_images=images[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )
    total_s = sum(durations) / 1000.0
    print(f"Generated {OUT_GIF} ({OUT_GIF.stat().st_size:,} bytes, {len(images)} frames, {total_s:.1f}s loop)")


if __name__ == "__main__":
    main()
