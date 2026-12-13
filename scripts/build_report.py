"""Build the technical report (docs/technical_report.docx) and its figures from the project results.

Numbers in the tables are read from results/ and experiments/results/, so the report stays in sync
with the latest runs.   Usage: python scripts/build_report.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from docx import Document  # noqa: E402
from docx.enum.text import WD_ALIGN_PARAGRAPH  # noqa: E402
from docx.shared import Cm, Pt, RGBColor  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
FIG = DOCS / "figures"
EXP = ROOT / "experiments" / "results"
FIG.mkdir(parents=True, exist_ok=True)


# ------------------------------------------------------------------ figures
def fig_architecture(path: Path) -> None:
    fig, ax = plt.subplots(figsize=(11, 6))
    ax.set_xlim(0, 100); ax.set_ylim(0, 60); ax.axis("off")
    src, proc, gen, ui = ("#fff4e0", "#c98a1b"), ("#eef7ee", "#3c8a3c"), ("#f3ecf8", "#7a4fa0"), ("#f2f2f2", "#666")

    def box(x, y, w, h, text, c, bold=False):
        ax.add_patch(plt.Rectangle((x, y), w, h, fc=c[0], ec=c[1], lw=1.2))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8,
                fontweight="bold" if bold else "normal", linespacing=1.3)

    def arrow(x1, y1, x2, y2, label=None):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", color="#555", lw=1.1))

    for x, t in [(1, "DATA SOURCES"), (23, "INDEXING / QUERY"), (48, "RETRIEVAL & CONTEXT"), (73, "GENERATION & UI")]:
        ax.text(x, 58.5, t, fontsize=8, color="#888", fontweight="bold")
    box(1, 46, 17, 10, "FEMA guide PDF\n36 pages", src)
    box(1, 33, 17, 10, "SQLite\nhouseholds, kits,\n3,511 earthquakes", src)
    box(1, 19, 17, 10, "USGS API (live)\n300 km, last year", src)
    box(1, 4, 17, 10, "User question\n(English / Turkish)", src)
    box(23, 46, 20, 10, "Chunking (fixed / section)\nbge-small embeddings\nChroma + BM25 index", proc)
    box(23, 4, 20, 10, "MarianMT tr-en\nLLM rewrite\n+ 2 query variants", proc)
    box(48, 4, 20, 10, "Hybrid retrieval\ndense + BM25 (RRF)\ntop-20 candidates", proc)
    box(48, 19, 20, 10, "Cross-encoder rerank\nbge-reranker-base\n+ corrective filter", proc)
    box(48, 33, 20, 10, "Context construction\nparent-document chunks\n+ [DB] + [USGS] facts", proc)
    box(73, 46, 22, 10, "Qwen2.5-1.5B + our\nQLoRA adapter\n-> JSON checklist", gen, bold=True)
    box(73, 26, 22, 10, "Prompt v2 (grounded)\nQwen2.5-3B (4-bit)\n-> cited answer", gen, bold=True)
    box(73, 4, 22, 10, "Streamlit UI (TR / EN)\nplan / ask / how it works\n/ data / evaluation", ui)
    arrow(18, 51, 23, 51)                 # PDF -> index
    ax.plot([43, 45.5, 45.5], [48, 48, 12], color="#555", lw=1.1)   # index -> hybrid, routed in the gap
    arrow(45.5, 12, 48, 12)
    arrow(18, 9, 23, 9); arrow(43, 9, 48, 9)
    arrow(58, 14, 58, 19); arrow(58, 29, 58, 33)
    arrow(18, 38, 48, 38)                 # SQLite -> context
    arrow(18, 24, 48, 35)                 # USGS -> context
    arrow(68, 38, 73, 32)                 # context -> answer
    arrow(18, 41, 73, 49)                 # SQLite -> checklist
    arrow(43, 53, 73, 53)                 # guide excerpts -> checklist
    arrow(84, 26, 84, 14)                 # answer -> UI
    ax.annotate("", xy=(95.5, 9), xytext=(95.5, 51), arrowprops=dict(arrowstyle="->", color="#555", lw=1.1,
                connectionstyle="bar,fraction=-0.08"))
    fig.savefig(path, dpi=200, bbox_inches="tight"); plt.close(fig)


def fig_ablation(path: Path) -> None:
    df = pd.read_csv(EXP / "3_advanced_rag.csv")
    labels = ["A dense only\n(baseline)", "B + BM25", "C + rewriting", "D + rewriting\n+ BM25",
              "E + rewriting\n+ BM25 + rerank\n(final)"][:len(df)]
    fig, ax = plt.subplots(figsize=(8, 3.2))
    x = range(len(df)); w = 0.38
    ax.bar([i - w / 2 for i in x], df["mrr@10 (en)"], w, label="English (19)", color="#3b6ea5")
    ax.bar([i + w / 2 for i in x], df["mrr@10 (tr)"], w, label="Turkish (4)", color="#c98a1b")
    ax.plot(list(x), df["mrr@10"], "ko--", lw=1, ms=4, label="All (23)")
    ax.set_xticks(list(x)); ax.set_xticklabels(labels, fontsize=7.5)
    ax.set_ylabel("MRR@10"); ax.set_ylim(0, 1); ax.legend(fontsize=8, frameon=False, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", alpha=.3)
    fig.savefig(path, dpi=200, bbox_inches="tight"); plt.close(fig)


# ------------------------------------------------------------------ docx helpers
doc = Document()
st = doc.styles["Normal"]; st.font.name = "Calibri"; st.font.size = Pt(10.5)
for s in doc.sections:
    s.top_margin = s.bottom_margin = Cm(2); s.left_margin = s.right_margin = Cm(2.2)


def H(text, level=1):
    h = doc.add_heading(text, level); h.paragraph_format.space_before = Pt(10 if level == 1 else 6)
    return h


def P(text, bold_prefix=None, italic=False):
    p = doc.add_paragraph(); p.paragraph_format.space_after = Pt(4)
    if bold_prefix:
        p.add_run(bold_prefix).bold = True
    r = p.add_run(text); r.italic = italic
    return p


def B(text, bold_prefix=None):
    p = doc.add_paragraph(style="List Bullet"); p.paragraph_format.space_after = Pt(1)
    if bold_prefix:
        p.add_run(bold_prefix).bold = True
    p.add_run(text)


def T(rows, header, widths=None, size=8.5):
    t = doc.add_table(rows=1, cols=len(header)); t.style = "Light Grid Accent 1"
    for i, h in enumerate(header):
        c = t.rows[0].cells[i]; c.text = ""; r = c.paragraphs[0].add_run(str(h)); r.bold = True; r.font.size = Pt(size)
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""; r = cells[i].paragraphs[0].add_run(str(v)); r.font.size = Pt(size)
    if widths:
        for row in t.rows:
            for i, w in enumerate(widths):
                row.cells[i].width = Cm(w)
    doc.add_paragraph().paragraph_format.space_after = Pt(0)
    return t


def caption(text):
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(text); r.italic = True; r.font.size = Pt(9); r.font.color.rgb = RGBColor(0x55, 0x55, 0x55)


def f3(v):
    return "–" if pd.isna(v) else f"{v:.3f}".rstrip("0").rstrip(".") if isinstance(v, float) else str(v)


# ------------------------------------------------------------------ content
fig_architecture(FIG / "architecture.png")
fig_ablation(FIG / "ablation.png")
ch = pd.read_csv(EXP / "1_chunking.csv")
rr = pd.read_csv(EXP / "2_reranking.csv")
ab = pd.read_csv(EXP / "3_advanced_rag.csv")
pr = pd.read_csv(EXP / "4_prompts.csv")
e2e = pd.read_csv(EXP / "5_end_to_end.csv")
ft = pd.read_csv(ROOT / "results" / "comparison.csv", index_col=0)
log = json.load(open(ROOT / "results" / "log_history.json"))
evals = [r for r in log if "eval_loss" in r]
train_first = next(r["loss"] for r in log if "loss" in r)
train_last = [r["loss"] for r in log if "loss" in r][-1]

t = doc.add_heading("Earthquake Preparedness Assistant for Households in Turkey", 0)
P("SENG 378 Generative AI – Final Project Technical Report – Group 6", italic=True)

H("1. Problem and value")
P("Turkey is one of the most earthquake-prone countries in the world; the 6 February 2023 Kahramanmaraş "
  "sequence (M7.8 and M7.5) showed again how much household preparation matters in the first 72 hours. "
  "Official guides explain what a family should do, but they are long, generic and not connected to a "
  "family's real situation: who lives in the home, what is already in the emergency kit, which items have "
  "expired, and how active the region is.")
P("Our assistant closes this gap. A household is stored in a database (members, ages, mobility, pets, building, "
  "kit inventory with expiry dates). The application (1) generates a personalised, page-cited preparedness "
  "checklist with a fine-tuned small language model, and (2) answers free questions in English or Turkish "
  "with an advanced RAG pipeline that grounds every statement in the guide, the database or a live "
  "earthquake API, and refuses questions the guide does not cover. Everything runs locally on an 8 GB GPU "
  "with open-weight models, so no household data leaves the machine.")

H("2. Data sources")
T([
    ["Unstructured", "FEMA P-2064 “Are You Ready?” (2021), 36 pages, 30 content pages",
     "Guide text for RAG; page numbers for citations. Public domain."],
    ["Structured (SQLite)", "20 provinces; 3,511 real M4+ earthquakes since 2000 (USGS catalogue, Turkey bbox, "
     "nearest province + distance); 4 synthetic households with members, pets and 6–8 kit items",
     "Profile and inventory for the checklist; SQL aggregation (counts by magnitude band, strongest event "
     "within 150 km via haversine); exact expiry comparison"],
    ["External API", "USGS FDSN Earthquake API (live)", "Earthquakes within 300 km of the household's "
     "province in the last 365 days; shown on a map and cited as [USGS]"],
    ["Vector DB", "Chroma, cosine, one collection per chunking strategy", "Dense retrieval"],
], ["Type", "Source", "Use"], [3, 6.5, 7])
P("Sources are combined at two points: the checklist prompt joins the SQLite profile/inventory with retrieved "
  "guide excerpts, and the question-answering context concatenates [DB] facts (kit status, building, earthquake "
  "history), [USGS] facts and guide passages, each with its own citation tag.")

H("3. System architecture")
doc.add_picture(str(FIG / "architecture.png"), width=Cm(16.5))
caption("Figure 1. Architecture: data sources (orange), question pipeline (green), generation (purple), "
        "fine-tuned checklist model (red).")
T([
    ["Embedding", "BAAI/bge-small-en-v1.5", "Small (33M), strong on retrieval benchmarks, fast on CPU/GPU; "
     "query instruction prefix used"],
    ["Reranker", "BAAI/bge-reranker-base", "Cross-encoder; scores (query, chunk) pairs jointly"],
    ["Fine-tuned generator", "Qwen2.5-1.5B-Instruct + QLoRA", "Fits training on 8 GB; good JSON following"],
    ["Answer / rewrite model", "Qwen2.5-3B-Instruct (4-bit NF4)", "1.5B was too weak for free QA (Section 8)"],
    ["Translators", "opus-mt-tr-en, opus-mt-tc-big-en-tr", "Turkish questions in, Turkish answers out (Section 9)"],
    ["UI", "Streamlit", "Turkish / English; 5 tabs: plan, ask, how it works, data sources, evaluation"],
], ["Component", "Model / tool", "Reason"], [3.2, 4.8, 8.5])

H("4. Chunking, embeddings and retrieval")
P("The PDF is extracted with pypdf page by page; text is normalised (quotes, dashes, the Unicode minus sign) and "
  "each chunk keeps its page range and section as metadata. Printed page numbers (PDF page − 4) are used so "
  "citations match the guide.")
B("800 characters with 150 characters overlap; the overlap starts at a word boundary. 107 chunks. "
  "Simple, but cuts through headings and lists.", "Fixed-size: ")
B("the guide's 61 table-of-contents headings split the text into sections, which are split into ~500 "
  "character children (max 900) that never cross a page break. Tiny tails (<120 chars) merge into the previous "
  "child, lone headings into the next. Every child is prefixed with its heading (“Title: …”), a light form of "
  "contextual retrieval. 159 chunks.", "Section-based (context-aware): ")
P("Retrieval combines dense search (Chroma) and BM25 keyword search; the two ranked lists are fused with "
  "Reciprocal Rank Fusion (k = 60). The top-20 candidates go to the cross-encoder reranker. Table 1 compares the "
  "two chunking strategies with dense retrieval only on the 23 questions that have gold pages; a chunk is "
  "relevant if it lies on a gold page and contains the answer keyword (checked against the PDF).")
T([[r.strategy, f3(r["hit@1"]), f3(r["hit@3"]), f3(r["hit@5"]), f3(r["mrr@10"])] for _, r in ch.iterrows()],
  ["Strategy", "Hit@1", "Hit@3", "Hit@5", "MRR@10"])
caption("Table 1. Chunking comparison (dense retrieval, original question).")
P("Section chunks are better on every measure (MRR 0.638 vs 0.577): a chunk that holds one complete "
  "instruction under its heading matches questions more precisely than an arbitrary window. The final system "
  "uses section chunks.")

H("5. Advanced RAG and reranking")
P("We implemented four techniques; each targets a concrete weakness we observed in this domain:")
B("users ask short, colloquial or Turkish questions, while the guide and the embedding model are English. "
  "Turkish questions are first translated by MarianMT, then Qwen2.5-3B rewrites the question into a search "
  "query plus two variants (JSON, few-shot). All variants are retrieved and fused.",
  "Query rewriting + multi-query: ")
B("guide wording such as “N95”, “whistle” or “gallon” is matched exactly by BM25 but weakly by small "
  "embeddings.", "Hybrid search (BM25 + dense, RRF): ")
B("small chunks retrieve precisely, but an instruction often continues in the next chunk; the neighbouring "
  "chunks of the same section are added, merged per page with [p.N] markers.", "Parent-document context: ")
B("chunks with a reranker score below 0.05 are dropped; if nothing relevant remains the system refuses "
  "without calling the generator. This prevents confident answers to out-of-scope questions.",
  "Corrective filter (CRAG-style): ")
rb, ra = rr.iloc[0], rr.iloc[1]
P(f"Reranking (Table 2) is measured on exactly the same 20 candidates: Hit@1 rises from {f3(rb['hit@1'])} to "
  f"{f3(ra['hit@1'])} and MRR@10 from {f3(rb['mrr@10'])} to {f3(ra['mrr@10'])}, at a cost of about "
  f"{ra['rerank_s']:.1f} s per question. The UI shows both rankings side by side with the old rank of each "
  "chunk. Example: for “What should I do if I am in bed?” the bi-encoder ranked the “Drop, Cover, Hold On” "
  "chunk 5th; the cross-encoder moved it to 2nd.")
T([[r.stage, f3(r["hit@1"]), f3(r["hit@3"]), f3(r["hit@5"]), f3(r["p@3"]), f3(r["mrr@10"])]
   for _, r in rr.iterrows()], ["Stage", "Hit@1", "Hit@3", "Hit@5", "P@3", "MRR@10"])
caption("Table 2. Retrieval before and after reranking (section chunks, rewriting + hybrid, top-20 candidates).")
doc.add_picture(str(FIG / "ablation.png"), width=Cm(15))
caption("Figure 2. Ablation against the dense-only baseline, by question language.")
T([[r.config, f3(r["hit@1"]), f3(r["mrr@10"]), f3(r["mrr@10 (en)"]), f3(r["mrr@10 (tr)"]),
    f"{r['latency_s']:.2f}"] for _, r in ab.iterrows()],
  ["Configuration", "Hit@1", "MRR@10", "MRR EN", "MRR TR", "Latency (s)"], [6.5, 1.6, 1.8, 1.8, 1.8, 2])
caption("Table 3. Advanced RAG ablation (latency excludes the rewrite LLM call, about 3 s).")
P("Query rewriting gives the largest single gain and is decisive for Turkish questions (MRR 0.03 → 0.65): "
  "English-only embeddings simply cannot match Turkish text. Hybrid search alone helps only slightly and, "
  "without a reranker, even hurts after rewriting (D < C) because RRF promotes keyword matches from unrelated "
  "sections. The reranker removes that noise; the full combination is best (MRR 0.899, Turkish 0.833).")

H("6. Prompt engineering")
P("Two answer prompts were compared with the same retrieval (full pipeline) on all 26 questions:")
B("one sentence: answer the question using the context.", "v1_basic – ")
B("six explicit rules (use only the context; cite [p.N], [DB] or [USGS] after every bullet; an exact refusal "
  "sentence when the context lacks the answer; 2–5 bullets in own words; a Sources line; answer language), one "
  "few-shot example deliberately from another topic (power outage, citing two pages), a reminder appended to "
  "the user turn, and context ordering with database/API facts first.", "v2_grounded – ")
p1, p2 = pr.iloc[0], pr.iloc[1]
T([[r.config.split(" ")[0], f3(r["keyword_recall"]), f3(r["has_citation"]), f3(r["citation_page_precision"]),
    f3(r["uses_db"]), f3(r["uses_api"]), f"{r['words']:.0f}", f"{r['latency_s']:.1f}"] for _, r in pr.iterrows()],
  ["Prompt", "Keyword recall", "Cited", "Page precision", "Uses DB", "Uses API", "Words", "Latency (s)"])
caption("Table 4. Prompt comparison. Keyword recall: share of gold answer keywords present in the answer.")
P(f"v2 raises keyword recall from {f3(p1['keyword_recall'])} to {f3(p2['keyword_recall'])}, makes "
  f"{p2['has_citation']*100:.0f}% of answers cite a source (v1: 0%), and makes the model actually use household "
  "and live data. v1 answers are longer and often copy context sentences that do not address the question. "
  f"Page precision of v2 citations is {f3(p2['citation_page_precision'])}; the remaining errors are mostly a "
  "neighbouring page (Section 9). The checklist task uses a third, structured-output prompt (strict JSON schema) "
  "that is identical in training and inference.")

H("7. Generative model fine-tuning")
P(bold_prefix="Task. ", text="Given a household profile, its kit inventory and retrieved guide excerpts, produce a JSON "
  "checklist: household summary, missing items with quantity, priority, reason and source page, expired items, "
  "prioritised actions and a readiness percentage. The base model fails this task (invalid JSON, invented "
  "quantities, wrong pages), and a reliable structured output is what the UI needs.")
P(bold_prefix="Base model. ", text="Qwen2.5-1.5B-Instruct (decoder-only transformer, 28 layers, Apache-2.0): strong instruction "
  "following for its size, long context (32k), and small enough for QLoRA training and fast inference on an "
  "8 GB laptop GPU next to the RAG models.")
P(bold_prefix="Dataset. ", text="No public dataset exists for this task, so we generated one with a seeded script "
  "(scripts/generate_ft_data.py, seed 42): 400 train / 50 validation / 50 test examples. Household profiles "
  "and inventories are synthetic and varied (1–6 members, infants, elderly, limited mobility, pets, cold "
  "provinces, 3/7/14-day targets, expired and partial items, distractor excerpts). Targets are computed by "
  "deterministic rules taken from the guide (e.g. one gallon ≈ 4 L per person per day, p.16; infant formula, "
  "pet food, medications, p.17; documents, p.18), so every label is correct and cites the page it came from. "
  "Examples are at most ~2.1k tokens. Reference date fixed to 2026-12-01 for reproducibility.")
P(bold_prefix="Method. ", text="QLoRA: 4-bit NF4 base, LoRA rank 16, alpha 32, dropout 0.05 on all linear projections (q, k, v, o, "
  "gate, up, down); TRL SFTTrainer with prompt–completion format so the loss covers only the answer; 2 epochs, "
  "learning rate 2e-4, cosine schedule, 5% warm-up, effective batch 8 (1 × 8 gradient accumulation), max length 3072, "
  "bf16, gradient checkpointing. Training took 100 steps / 20 minutes on an RTX 4070 Laptop (peak 6.6 GB).")
P(bold_prefix="Training results. ", text=f"Training loss fell from {train_first:.2f} to {train_last:.3f}; validation loss from "
  f"{evals[0]['eval_loss']:.4f} to {evals[-1]['eval_loss']:.4f} with no sign of over-fitting "
  "(results/loss_curve.png).")
names = {"valid_json": "Valid JSON", "schema_ok": "Schema correct", "missing_p": "Missing items precision",
         "missing_r": "Missing items recall", "missing_f1": "Missing items F1", "expired_f1": "Expired items F1",
         "citation_in_context": "Cited page in context", "citation_correct": "Cited page correct",
         "pct_abs_err": "Readiness % abs. error", "latency_s": "Latency (s)"}
T([[names[k], f3(r["base"]), f3(r["fine-tuned"])] for k, r in ft.iterrows()],
  ["Metric (50 held-out examples)", "Base", "Fine-tuned"], [7, 3, 3])
caption("Table 5. Base vs fine-tuned model on the same held-out test set (greedy decoding).")
P("Fine-tuning turns an unusable output into a reliable one: every answer is valid JSON with the right "
  "schema, missing-item F1 rises from 0.05 to 0.80, and cited pages are correct in 99.6% of items (base: 9%). "
  "The one weak spot is expired items (F1 0.47): comparing dates is hard for a 1.5B model. We therefore "
  "compute expired items with an exact SQL date comparison in the application and let the model focus on "
  "planning. Latency increases slightly because the fine-tuned model writes complete checklists. In the app "
  "the adapter runs on the bf16 base; the same base with the adapter disabled is reused, so only one 1.5B "
  "model is in memory.")

H("8. End-to-end evaluation")
P("The evaluation set (experiments/eval_set.jsonl) has 26 questions: 17 English and 4 Turkish guide "
  "questions, 3 questions that need the database or the live API (kit status: guide + database; earthquake history: database; recent earthquakes: API + guide) and 2 out-of-scope "
  "questions that must be refused; 7 easy, 12 medium, 7 hard. Every gold page was checked to contain the "
  "answer keyword. Table 6 compares a baseline RAG (dense only, no rewriting, reranking or filter) with the "
  "final system, both with prompt v2.")
T([[("Baseline RAG" if r.config.startswith("baseline") else "Final system"), f3(r["gold_page_in_context"]),
    f3(r["keyword_recall"]), f3(r["citation_page_precision"]), f3(r["refusal_correct"]), f3(r["uses_db"]),
    f3(r["uses_api"]), f"{r['latency_s']:.1f}"] for _, r in e2e.iterrows()],
  ["System", "Gold page in context", "Keyword recall", "Page precision", "Refusal correct", "Uses DB",
   "Uses API", "Latency (s)"])
caption("Table 6. End-to-end comparison on 26 questions (refusal correct: answered vs refused as expected).")
P("The final system always gives the generator the right page (baseline: 87%; the misses are all Turkish "
  "questions) and refuses both out-of-scope questions; the baseline answered “The capital of France is Paris "
  "[p.6]”, a hallucination with a fake citation. Keyword recall is almost equal, which shows the limit of this "
  "metric: on q18 (Turkish, kit contents) the baseline answered about disinfecting surfaces from the wrong "
  "pages, while the final system listed correct kit items with different words. Two costs are real: latency "
  "(+2.5 s, mostly the rewrite call) and slightly lower citation page precision, because parent-document context "
  "gives the model more pages to choose from.")
P("", bold_prefix="Successful examples.")
B("“Elektrik kesintisinde mum kullanmalı mıyım?” → translated, rewritten to “using candles during a power "
  "outage”, answer: do not use candles, use flashlights [p.10].")
B("“Have there been strong earthquakes near us?” (Kahramanmaraş household) → “strongest: M7.8 on 2023-02-06” "
  "[DB], recent events [USGS].")
B("“What is the capital of France?” → all chunks below the relevance threshold → fixed refusal sentence, no "
  "generation.")
P("", bold_prefix="Unsuccessful examples.")
B("q22 “Is our kit up to date?” – says to replace expired food and medication [DB] but does not list every "
  "expired item; the plan tab (SQL) does.")
B("q24 “Recent earthquakes near us?” – cites [USGS] but omits magnitudes and dates; the map shows them.")
B("Citation drift: “check the kit every six months” is on p.17/p.23 but is sometimes cited as p.16 or p.18.")

H("9. Iterations, limitations and responsible AI")
P("The evaluation was run three times (archived in experiments/archive/); each run exposed a defect that we "
  "fixed:")
B("Run 1: the 1.5B rewriter translated “mum” (candle) as “fire extinguisher”, so the corrective filter refused a "
  "valid question. Qwen2.5-3B alone produced “lighter”. Fix: a dedicated MarianMT translator, and the reranker "
  "now takes the best score over all query variants.")
B("Run 2: an empty rewrite made the reranker score every chunk as relevant and the system answered an "
  "out-of-scope question; the 3B model ignored [USGS] facts placed after long excerpts. Fix: drop empty queries; "
  "put database and API facts first, one fact per line, with an explicit instruction to use them.")
P("Further design decisions: the 1.5B model copied context and cited wrong pages in free QA, so a 3B model "
  "answers questions while the fine-tuned 1.5B model handles the task it was trained for. The 3B model's Turkish "
  "answers once said to go outside during shaking – the opposite of the guide. The model therefore always writes "
  "the grounded answer in English; when the user selects Turkish, a dedicated MT model (opus-mt-tc-big-en-tr) "
  "translates it line by line with the citation tags kept, which preserves negations such as “do not run "
  "outside”. Checklist texts come from the fine-tuning templates, so they use a reviewed Turkish phrase table "
  "(100% coverage on the 100 test/validation targets) instead of MT.")
P("Limitations: synthetic households; Turkish answers are machine-translated (occasional literal wording); a single source document (FEMA, US-oriented, "
  "not AFAD); keyword-based answer metrics instead of human or LLM-judge scoring; 26 questions; checklist "
  "generation takes about 50–80 s on a laptop GPU.")
P("Responsible AI and privacy: no real personal data is used; everything runs locally; every answer carries "
  "a source; out-of-scope questions are refused; exact facts (expiry dates, earthquake history) come from SQL "
  "rather than the model; the UI states that the assistant gives general guidance and does not replace "
  "official authorities. The guide and the USGS data are public domain; all models are open-weight.")

H("10. Reproducibility")
P("All steps are scripted and seeded: scripts/generate_ft_data.py (dataset), notebooks/finetune_qlora.ipynb "
  "(training and base vs fine-tuned evaluation; runs locally or on Colab), scripts/build_data.py (chunks, "
  "Chroma, SQLite), experiments/run_experiments.py (all retrieval and answer experiments) and "
  "scripts/build_report.py (this report's tables and figures). Setup and demo instructions are in README.md.")

out = DOCS / "technical_report.docx"
doc.save(out)
print("saved", out)
