# Failure analysis and improvement of multi-hop RAG

Stage 3 practical research mini-project on [MultiHop-RAG](https://github.com/yixuantt/MultiHop-RAG)
([dataset](https://huggingface.co/datasets/yixuantt/MultiHopRAG), COLM 2024).

A hybrid-retrieval RAG baseline (BM25 + dense + cross-encoder + LLM) is built, its failures are traced
stage by stage, and one failure type is addressed: **required articles being crowded out of the context
when a compound question is re-ranked as a whole**. The remedy splits the question into one sub-query per
article, retrieves and re-ranks each, and fills the context round-robin.

## Headline results (240 held-out questions)

| Metric | Baseline | Improved |
|---|---|---|
| Evidence Recall@8 (180 answerable) | 0.406 | 0.671 |
| Evidence Completeness@8 | 0.089 | 0.406 |
| Answer accuracy (all 240) | 0.542 | 0.812 |
| Grounded accuracy (correct **and** complete evidence, answerable) | 0.061 | 0.361 |
| False abstention rate (answerable) | 0.600 | 0.183 |
| Null abstention recall (60 unanswerable) | 1.000 | 1.000 |

Read these with the limitations below and in the report; in particular, many correct answers are given
without complete evidence.

## Deliverables

| Deliverable | Location |
|---|---|
| Source code (baseline and improved) | [`src/mhrag/`](src/mhrag), [`scripts/`](scripts) |
| Research report (PDF, 6 pages) | [`report/report.pdf`](report/report.pdf) |
| Main results (CSV / JSON) | [`results/metrics_eval.csv`](results/metrics_eval.csv), [`results/comparison_eval_baseline_vs_improved.csv`](results/comparison_eval_baseline_vs_improved.csv), `results/per_question_*.csv` |
| Representative failure cases | [`results/representative_failure_cases.md`](results/representative_failure_cases.md) (also `.csv`, `.json`) |
| All failures, classified | `results/failures/` |
| Ablations | `results/ablation_dev.csv`, `results/ablation_eval.csv` |
| Raw runs (rankings, sub-queries, answers) | `results/runs/*.jsonl` |

## Execution environment

* Apple M4, 16 GB RAM, macOS (Darwin 25.5); retrieval models run on MPS (CPU or CUDA are picked
  automatically elsewhere, not tested).
* Python 3.14.3; pinned packages in [`requirements.txt`](requirements.txt): PyTorch 2.15,
  Transformers 5.24.1, sentence-transformers 6.3.0, rank-bm25 0.2.2, NumPy, Matplotlib, ReportLab, pytest.
* The DeepSeek API is called with the Python standard library (no SDK).

| Role | Model | Pinned revision |
|---|---|---|
| Dense retrieval | `BAAI/bge-small-en-v1.5` (MIT) | see `download_lock.json` |
| Re-ranking | `cross-encoder/ms-marco-MiniLM-L6-v2` (Apache-2.0) | see `download_lock.json` |
| Answering and query decomposition | DeepSeek API `deepseek-flash` (served 26 Nov 2026), thinking disabled, temperature 0 | hosted; responses cached |
| Dataset | `yixuantt/MultiHopRAG` (ODC-BY) | see `download_lock.json` |

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

```bash
.venv/bin/python scripts/00_download.py
```

The download is about 240 MB (dataset and two retrieval models), checked against the hashes in
`download_lock.json`.

**API key.** Needed only for requests that are not already in `results/llm_cache.jsonl`. Copy
`.env.example` to `.env` and fill in `DEEPSEEK_API_KEY`, or export that variable. `.env` is git-ignored.

## Reproducing the experiments

Everything, in order (about 1 hour on an M4, mostly the two retrieval ablations):

```bash
./run_all.sh
```

Checked on the same machine: rebuilding chunks and embeddings and re-running baseline Dev, improved Dev
and baseline Evaluation (400 runs) without an API key gave identical rankings, answers and question splits.

With the shipped cache, an unchanged re-run sends no API requests. To regenerate all model answers, delete
`results/llm_cache.jsonl` first: this took about 1,200 requests, 1.47 M input tokens, roughly US$0.22 at
off-peak list prices (peak hours cost double). A single process refuses to send more than 600 new requests
(`llm_max_new_calls`). A fresh run may differ slightly because the hosted model can change.

| Step | Command (prefix `.venv/bin/python scripts/`) | API requests when uncached |
|---|---|---|
| Select questions, chunk, index | `01_prepare.py` | 0 |
| Run a system | `02_run.py --system baseline\|improved --split dev\|eval` | 1 per question (improved: 2) |
| Retrieval only | `02_run.py --system baseline --split dev --retrieval-only` | 0 (improved: 1 per question) |
| Metrics and paired comparison | `03_evaluate.py --split dev\|eval` | 0 |
| Retrieval ablation | `04_ablation.py --split dev\|eval` | 1 per question (decomposition) |
| Oracle-context diagnostic | `05_oracle_diagnostic.py --split dev\|eval` | 1 per answerable question |
| Failure classification | `06_analyze_failures.py --system S --split P [--cases]` | 0 after the above |
| Report | `07_report.py [--author "Name"]` | 0 |
| Case probes | `08_case_probes.py` | 2 |

Tests (no models or network needed): `.venv/bin/python -m pytest -q`

## Pipeline

| Stage | Baseline | Improved |
|---|---|---|
| Chunking | sentence-aware, ≤200 tokens, ≤50 overlap, title/source/date header (9,559 chunks) | same |
| Query | the question | LLM writes ≤4 sub-queries from the question only |
| First stage | BM25 top 100 + dense top 100, RRF (k = 60) | same, per sub-query |
| Re-ranking | top 50 against the question | top 50 against each sub-query |
| Context | top 8 | round-robin over sub-query rankings, 8 chunks |
| Answering | strict prompt, "Insufficient information." allowed | same |

All settings are in [`src/mhrag/config.py`](src/mhrag/config.py).

## Experimental design

* **Questions:** 320 of 2,556, equal numbers per type (inference, comparison, temporal, null): 240
  Evaluation (60 per type) and 80 Development (20 per type), seed 42. Within a type, the mix of evidence
  counts is preserved.
* **Separation:** Evaluation is drawn first. Dev shares no question, no evidence sentence and no
  near-duplicate question with it (25 source articles do appear in both).
* **Leakage control:** the systems read `data/processed/{split}_queries.jsonl` (ID and question text only;
  other fields are rejected). Ground truth sits in `*_gold.jsonl`, used only by evaluation and analysis.
  The oracle diagnostic and case probes deliberately use ground truth and are not part of either system.
* **Freeze:** the improved variant was chosen on Dev; `results/design_freeze.json` records settings, prompt
  and source hashes written before the first Evaluation run. The Evaluation ablation and oracle runs came
  afterwards and changed nothing in either system.

## Metric definitions

* **Evidence item:** a ground-truth fact sentence located as a character span in its article (duplicates
  removed). Retrieved at K if the top-K chunks of that article cover at least 50% of the span
  (`*_strict` columns require 100%).
* **Evidence Recall@K:** mean over answerable questions of retrieved items / required items.
* **Evidence Completeness@K:** fraction of answerable questions with all items retrieved.
* **doc_recall@K** (extra): same as recall, counting whole articles.
* **Answer accuracy:** normalised text; Yes/No-type answers match by polarity (with synonyms such as
  consistent / agree); names match exactly, inside a short answer, as a surname, or without a generic
  suffix. Null questions are correct only if the system abstains. See `answer_correct` in
  [`src/mhrag/metrics.py`](src/mhrag/metrics.py).
* **Insufficient information:** null abstention recall, false abstention rate, abstention precision and F1.
* **Grounded accuracy** (extra): answerable questions both correct and complete at K = 8.
* **Statistics:** paired bootstrap 95% interval (10,000 resamples) and exact McNemar test.

## Main limitations

* Even after the improvement, 59% of answerable Evaluation questions miss some evidence.
* Dev turned out easier than Evaluation (Completeness@8 0.70 vs 0.41) because of the no-shared-evidence
  filter.
* Many correct answers come without complete evidence (Yes/No format, frequent answer entities).
* Null questions are easy here: both systems refuse all of them.
* A source-name filter, tied on Dev and therefore not selected, scored higher on Evaluation
  (Recall@8 0.707 vs 0.671). It was not adopted after the fact.
* One answering model and one run.

The narrative in `scripts/report_text.py` and `analysis/case_notes.json` was written for the shipped
results; re-read it if you change the experiments.
