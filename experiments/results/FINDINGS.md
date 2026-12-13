# Evaluation findings (run 3, 2026-12-13)

Evaluation set: 26 questions (`experiments/eval_set.jsonl`): 17 English PDF, 4 Turkish PDF,
3 multi-source (PDF + SQLite / USGS API), 2 out-of-scope (must be refused). 23 have gold pages.
Easy 7, medium 12, hard 7. Gold pages were checked: each contains the answer keyword in the PDF text.

## 1. Chunking (dense retrieval only, `1_chunking.csv`)
| Strategy | Hit@1 | Hit@5 | MRR@10 |
|---|---|---|---|
| fixed (800 chars, 150 overlap) | 0.435 | 0.739 | 0.577 |
| section (TOC headings, page-aware) | 0.522 | 0.783 | 0.638 |

Section chunks win, so they are the default.

## 2. Reranking (`2_reranking.csv`)
The same top-20 hybrid candidates are compared before and after `bge-reranker-base`.

| Stage | Hit@1 | MRR@10 |
|---|---|---|
| Before reranking | 0.609 | 0.736 |
| After reranking | 0.870 | 0.899 |

Reranking adds about 0.4 s per question.

## 3. Advanced RAG ablation (`3_advanced_rag.csv`)
| Config | MRR@10 | MRR@10 TR |
|---|---|---|
| A dense only | 0.638 | 0.031 |
| B + hybrid BM25 | 0.663 | 0.031 |
| C + query rewriting (incl. translation) | 0.767 | 0.646 |
| D + rewriting + hybrid | 0.736 | 0.521 |
| E + rewriting + hybrid + rerank (final) | 0.899 | 0.833 |

- Query rewriting is the biggest single gain. It matters most for Turkish questions: English-only embeddings cannot match Turkish text.
- Hybrid search alone helps little. Without the reranker it even hurts slightly (D < C), because RRF adds keyword-matched noise. The reranker then filters that noise out.

## 4. Prompts (`4_prompts.csv`, full retrieval, 26 questions)
| Prompt | Keyword recall | Cited answers | Uses DB / API facts | Words |
|---|---|---|---|---|
| v1_basic | 0.736 | 0.00 | 0 / 0 | 65 |
| v2_grounded | 0.875 | 0.92 | 1 / 1 | 54 |

- v2 makes answers cited, shorter and more correct.
- v1 never cites a source and ignores the database and API facts.

## 5. End to end (`5_end_to_end.csv`)
| System | Gold page in context | Keyword recall | Citation page precision | Correct refusals | Latency |
|---|---|---|---|---|---|
| Baseline RAG | 0.87 | 0.889 | 0.761 | 0.962 | 5.3 s |
| Final system | 1.00 | 0.875 | 0.671 | 1.000 | 7.8 s |

- The final system always gives the model the right page.
  - The baseline missed q18, q20 and q21, all Turkish questions.
  - On q18 the baseline answered about disinfecting surfaces instead of the kit contents.
- The final system refused both out-of-scope questions. The baseline answered "The capital of France is Paris [p.6]", with a fake citation.
- Keyword recall is nearly equal for the two systems. This metric is coarse: the final q18 answer lists correct kit items, but not the exact keywords "water"/"flashlight".
- Citation page precision is lower for the final system. Parent-document context gives the model more pages, and the 3B model sometimes cites a neighbour page.

## Iterations (archived in `experiments/archive/`)
- **Run 1:** the 1.5B rewriter mistranslated "mum" (candle) as "fire extinguisher". The corrective filter then refused a valid Turkish question.
  - Fix: a MarianMT tr-en translator before rewriting.
  - Fix: the reranker uses the best score over all query variants.
- **Run 2:**
  - An empty rewrite made the reranker score everything as relevant, so the system answered "capital of France".
    - Fix: drop empty queries.
  - The 3B model ignored [USGS] facts placed after long guide excerpts.
    - Fix: put DB/API facts first, as separate lines.
    - Fix: tell the model explicitly to use them.

## Failure cases to discuss
- **q22** (household kit): the model says to replace expired food and medications [DB], but does not list all expired items. The checklist tab (SQL) does list them.
- **q24** (recent quakes): the model cites [USGS] but gives no magnitudes or dates. The live map in the UI shows them.
- **Citation drift:** "every six months" is on p.17/p.23, but the model sometimes cites p.16 or p.18.
- **q09:** the answer is correct, but it paraphrases "out-of-state", so keyword recall is 0. This is a limitation of the metric.
