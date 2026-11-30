# Start here

Multi-hop RAG: failure analysis and improvement (Stage 3 mini-project).

## Before you submit

* This project was built with AI assistance (Claude Code). Check your course rules on AI use and on
  using work someone else shared with you, and disclose both where required.
* If two people submit the same work, it is likely to be treated as plagiarism or collusion. Ask your
  instructor if you are unsure what is allowed.
* Only submit work you can explain. Section 2 helps you check that.

## 1. What the project does

Each question needs facts from two or more news articles. The **baseline** searches with the whole
question (keyword search + embedding search, then re-ranking), gives the top 8 passages to a language
model and asks for a short answer.

**Main failure found:** the whole-question re-ranker often filled most of the 8 passages from one
article, so the other required article was missing.

**Improvement:** a language model splits the question into one search query per article. Each query is
searched and re-ranked separately, and the results are mixed into the 8 passages in turn.

Results on 240 held-out questions:

| Metric | Baseline | Improved |
|---|---|---|
| Evidence Recall@8 | 0.406 | 0.671 |
| Evidence Completeness@8 | 0.089 | 0.406 |
| Answer accuracy | 0.542 | 0.812 |

## 2. How to understand it

Read in this order:

1. `report/report.pdf` – the whole study in 6 pages.
2. `results/representative_failure_cases.md` – ten real failures with their evidence and causes.
3. `README.md` – design, metric definitions and limitations.
4. The code, in pipeline order (all in `src/mhrag/`): `data.py`, `chunking.py`, `retrieval.py`,
   `generation.py`, `improved.py`, `metrics.py`, `failures.py`.

Check that you can answer these (the report and README contain the answers):

* What is the difference between a retrieval failure and a generation failure here?
* How do Evidence Recall@K and Evidence Completeness@K differ?
* Why are the development and evaluation questions kept separate, and what stops answers leaking into
  the system?
* Why does splitting the question help? Which other idea was tried and rejected?
* Why can an answer be correct even though evidence is missing?
* Why is a 100% refusal rate on unanswerable questions less impressive than it looks?
* A source-name filter scored higher on the evaluation set. Why was it still not adopted?

## 3. How to run it

Tested only on an Apple-silicon Mac with Python 3.14.3. You need Python 3.12 or newer (3.14 is the safe
choice), an internet connection and a few GB of free disk space. Run all commands inside this folder.

### macOS or Linux

```bash
python3 -m venv .venv
```

```bash
.venv/bin/pip install -r requirements.txt
```

```bash
.venv/bin/python scripts/00_download.py
```

The last command fetches about 220 MB (two search models; the dataset is already included).

Quick check:

```bash
.venv/bin/python -m pytest -q
```

Reproduce all experiments (about 1 hour on an M4):

```bash
./run_all.sh
```

### Windows (not tested)

```bash
py -m venv .venv
```

```bash
.venv\Scripts\python -m pip install -r requirements.txt
```

```bash
.venv\Scripts\python scripts\00_download.py
```

```bash
.venv\Scripts\python -m pytest -q
```

To run everything, use Git Bash:

```bash
PYTHON=.venv/Scripts/python ./run_all.sh
```

### API key

Saved model answers are included (`results/llm_cache.jsonl`), so an unchanged run on a similar machine
needs no key. A key is needed if you change anything, or if your machine ranks some passages slightly
differently. Use **your own** DeepSeek key: copy `.env.example` to `.env` and put the key after
`DEEPSEEK_API_KEY=`. Never share or upload `.env`. Regenerating all answers cost about US$0.22
(estimate, off-peak prices).

`run_all.sh` overwrites the files in `results/` and `report/`, so keep the original zip.

## 4. How to submit

The assignment asks for three things:

| Required | Where it is |
|---|---|
| GitHub repository with source code, environment details and README | this folder (you create the repository) |
| PDF research report, about 4–6 pages | `report/report.pdf` |
| CSV/JSON of main results and failure cases | `results/metrics_eval.csv`, `results/comparison_eval_baseline_vs_improved.csv`, `results/representative_failure_cases.csv` / `.json` |

**Put your name on the report** (after installing the requirements and running the download step):

```bash
.venv/bin/python scripts/07_report.py --author "Your Name"
```

**Create the GitHub repository.** Make an empty repository on github.com, then run these, replacing the
address with yours:

```bash
git init -b main
```

```bash
git add -A
```

```bash
git commit -m "Multi-hop RAG failure analysis and improvement"
```

```bash
git remote add origin https://github.com/YOUR-USERNAME/YOUR-REPOSITORY.git
```

```bash
git push -u origin main
```

`.gitignore` already keeps the API key file, the models and the virtual environment out of the
repository. If the repository is private, give your instructor access.

## Not in the zip

The virtual environment, the search models, the cached passage index and any API key. The commands
above recreate everything except the key.
