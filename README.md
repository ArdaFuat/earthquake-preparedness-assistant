# Earthquake Preparedness Assistant for Households in Turkey

SENG 378 Generative AI final project, Group 6.

This assistant helps a household in Turkey prepare for earthquakes. It combines four sources:
- an official preparedness guide (PDF);
- a household database: members, pets, building, emergency-kit inventory;
- the real earthquake history of the province;
- live earthquake data from the USGS API.

It offers two features:
1. **My preparedness plan.** A fine-tuned Qwen2.5-1.5B (QLoRA) model turns the household profile and kit inventory into a personalised checklist. The checklist contains missing items with quantities, expired items, prioritised actions and a readiness score, and every item cites a guide page.
2. **Ask the guide.** Users can ask free questions in English or Turkish. An advanced RAG pipeline answers them with citations to guide pages `[p.N]`, the database `[DB]` and the live API `[USGS]`. It refuses questions that the guide does not cover.

## Requirement map

| Requirement | Where |
|---|---|
| PDF document, 30-40 pages | FEMA P-2064 *Are You Ready?* (2021), 36 pages (30 content pages), `data/raw/fema_are_you_ready.pdf` |
| Structured database | SQLite `data/app.db`: 20 provinces, 3,511 real M4+ earthquakes (USGS catalogue, 2000 to now), 4 synthetic households with members, pets and kit items. Filtering, aggregation and date queries live in `prep/db.py` |
| Vector database | Chroma (persistent, cosine), `data/chroma`, one collection per chunking strategy |
| External API | USGS FDSN Earthquake API: earthquakes within 300 km of the province in the last 365 days (`prep/usgs.py`) |
| Embedding model | `BAAI/bge-small-en-v1.5` |
| Generative models | `Qwen/Qwen2.5-1.5B-Instruct` + our LoRA adapter (checklist); `Qwen/Qwen2.5-3B-Instruct`, 4-bit (answers, query rewriting) |
| 2 chunking strategies | `fixed` (800 chars, 150 overlap) and `section` (guide headings, page-aware, heading prefix) in `prep/ingest.py` |
| Reranking | `BAAI/bge-reranker-base` cross-encoder; before/after table in the UI (`prep/retrieval.py`) |
| Advanced RAG (4) | Query rewriting + multi-query (with tr-en translation), hybrid BM25 + dense (RRF), parent-document context, corrective filter (`prep/pipeline.py`) |
| Prompt engineering | `v1_basic` vs `v2_grounded` (rules, few-shot, citation format, refusal) in `prep/prompts.py` |
| Fine-tuning | QLoRA SFT in `notebooks/finetune_qlora.ipynb`, data in `data/finetune/`, adapter in `outputs/qwen2.5-1.5b-prep-lora/`, results in `results/` |
| Evaluation (26 questions) | `experiments/eval_set.jsonl`, `experiments/run_experiments.py`, results in `experiments/results/` (see `FINDINGS.md`) |
| UI | Streamlit, `app/streamlit_app.py` |

## Project structure

```
app/streamlit_app.py          Streamlit UI (5 tabs, Turkish / English)
app/i18n.py                   interface texts in both languages
app/how_it_works.py           'How it works' tab: step-by-step tour of one question
prep/
  config.py                   paths, model names, thresholds
  ingest.py                   PDF -> pages -> fixed / section chunks
  retrieval.py                Chroma index, dense, BM25, RRF hybrid, reranker, parent context
  db.py                       SQLite schema, USGS catalogue import, household queries
  usgs.py                     live USGS API client (cache, retries)
  translate.py                tr->en questions (opus-mt-tr-en), en->tr answers (opus-mt-tc-big-en-tr) + reviewed checklist phrases
  llm.py                      model loading (4-bit / bf16 + LoRA), generation
  prompts.py                  rewriting prompt, v1 / v2 answer prompts
  pipeline.py                 ask() and checklist() end-to-end
scripts/
  generate_ft_data.py         synthetic fine-tuning dataset (seeded)
  build_notebook.py           generates the fine-tuning notebook
  build_data.py               builds chunks, Chroma index and SQLite
  live_monitor.py             live training monitor window
  build_report.py             builds docs/technical_report.docx from the result files
finetune/metrics.py           checklist metrics (JSON validity, F1, citation accuracy)
notebooks/finetune_qlora.ipynb  QLoRA training + base vs fine-tuned evaluation
experiments/                  evaluation set, experiment runner, results, archived runs
docs/                         technical report (docx + pdf) and figures; rebuilt by scripts/build_report.py
data/                         raw PDF, chunks, fine-tuning data, app.db, chroma (generated)
results/                      fine-tuning results (metrics, predictions, loss curve)
outputs/                      trained LoRA adapter
```

## Setup

Tested on Windows 11 with Python 3.13 and an NVIDIA RTX 4070 Laptop GPU (8 GB). The models need about 6.6 GB of VRAM at peak. A CUDA GPU is strongly recommended.

```bash
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

Set these environment variables before running anything:

```bash
set USE_HUB_KERNELS=0             # Linux/macOS: export USE_HUB_KERNELS=0
set PYTHONIOENCODING=utf-8
```

The first run downloads the models from Hugging Face, about 9 GB in total. After that, you can set `HF_HUB_OFFLINE=1`.

### 1. Build the data layer

The repository already contains `data/chunks` and `data/app.db`. To rebuild everything:

```bash
python scripts/build_data.py            # chunks + Chroma index + SQLite (downloads USGS catalogue)
python scripts/build_data.py --no-fetch # same, without re-downloading the catalogue
```

### 2. Fine-tuning (optional: the trained adapter is included)

```bash
python scripts/generate_ft_data.py --seed 42 --train 400 --val 50 --test 50
jupyter nbconvert --to notebook --execute notebooks/finetune_qlora.ipynb --output ../results/finetune_qlora_executed.ipynb
```

- The full run takes about 20 minutes of training plus about 25 minutes of evaluation on an RTX 4070.
- `SMOKE=1` runs a 2-5 minute check instead.
- The notebook also runs on Google Colab with a T4 GPU.
- `python scripts/live_monitor.py` shows a live loss and progress window during training.

### 3. Run the application

```bash
python -m streamlit run app/streamlit_app.py
```

Open http://localhost:8501. The first answer takes about 1 minute, because the models load on first use. Later answers take 4-12 s, and a checklist takes about 50-80 s.

### 4. Reproduce the evaluation

```bash
python experiments/run_experiments.py retrieval   # chunking, reranking, advanced RAG ablation (~2 min)
python experiments/run_experiments.py answers     # prompt v1/v2, baseline vs final system (~20 min)
```

Results are written to `experiments/results/*.csv`, with per-question details in `experiments/results/details/`. The Evaluation tab of the app also shows them.

## Demo instructions (live presentation)

1. Start the app and open the **My preparedness plan** tab. Select *Yilmaz family (Istanbul, old building)*.
   - The profile and kit inventory come from SQLite. Expired items are highlighted.
2. Click **Generate my preparedness plan** (about 1 minute).
   - Show the missing items with quantities, the expired items, and the page-cited actions produced by the fine-tuned model.
   - Further down: earthquake history (SQLite) and the live USGS map.
3. Switch **Dil / Language** to Türkçe or English: the whole interface, the answers and the plan change language.
4. Open **Ask the guide**:
   - *"What should I do during an earthquake if I am in bed?"* Open "Retrieval: before vs after reranking" to show how the reranker moves the relevant chunk up.
   - *"Elektrik kesintisinde mum kullanmalı mıyım?"* Open "Translation + query rewriting" to show the Turkish question translated and rewritten.
   - *"Have there been strong earthquakes near us?"* (select "Student flat (Kahramanmaras)"). The answer cites `[DB]` (M7.8, 2023-02-06) and `[USGS]`.
   - *"What is the capital of France?"* The corrective filter refuses it.
5. Open **How it works** to see the journey of the last question, step by step.
6. Switch the sidebar toggles off (rewriting, reranking, prompt v1) and ask the same question again. This shows each technique's effect.
7. Open **Evaluation**: fine-tuning comparison, loss curve, the five experiment tables, and the findings.

## Key results

| | Baseline | Final / fine-tuned |
|---|---|---|
| Retrieval MRR@10 (23 questions) | 0.638 (dense only) | 0.899 (rewrite + hybrid + rerank) |
| Turkish questions MRR@10 | 0.031 | 0.833 |
| Answers with citations (prompt v1 vs v2) | 0.00 | 0.92 |
| Out-of-scope questions refused | 1 of 2 | 2 of 2 |
| Checklist missing-items F1 (base vs fine-tuned) | 0.053 | 0.802 |
| Checklist citation correctness | 0.09 | 0.996 |

See `experiments/results/FINDINGS.md` and the technical report for the full analysis, including the failure cases.

## Responsible AI and data notes

- **Household data:** all households are synthetic. No personal data is collected or stored, and the app runs fully locally.
- **Answer language:** the interface can be switched between Turkish and English. The model always writes the grounded answer in English. In our tests the 3B model's own Turkish output contained unsafe advice that contradicted the guide ("go outside" during shaking). A Turkish answer is therefore a machine translation of the English answer (`Helsinki-NLP/opus-mt-tc-big-en-tr`), and the citation tags are kept. The English original is one click away. Checklist items, reasons and actions come from a fixed vocabulary, so they use reviewed Turkish wording instead of machine translation.
- **Expired items:** the database computes them exactly, not the model.
- **Refusals:** questions without relevant guide content are refused.
- **Scope:** the assistant gives general preparedness guidance from FEMA. It does not replace AFAD or local authorities.
- **Licences and sources:**
  - The FEMA guide is a US government work in the public domain.
  - The USGS earthquake data is public domain.
  - The Qwen2.5 and BGE models are open-weight (Apache-2.0 / MIT).
