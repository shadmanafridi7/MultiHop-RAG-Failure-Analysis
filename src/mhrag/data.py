"""Dataset loading, evidence span location, and Dev / Evaluation selection.

Leakage rule: the retrieval and generation code only ever receives
``{split}_queries.jsonl`` (question id + question text). Answers, evidence and
question type live in ``{split}_gold.jsonl``, which only evaluation and failure
analysis read.
"""
from __future__ import annotations

import random
import re
from collections import defaultdict

from .config import CFG, DATA_PROC, DATA_RAW, QUESTION_TYPES, Config
from .io import read_json, write_json, write_jsonl


def load_corpus() -> list[dict]:
    docs = read_json(DATA_RAW / "corpus.json")
    for i, d in enumerate(docs):
        d["doc_id"] = i
    return docs


def load_questions() -> list[dict]:
    questions = read_json(DATA_RAW / "MultiHopRAG.json")
    for i, q in enumerate(questions):
        q["qid"] = f"q{i:04d}"
    return questions


def locate_span(body: str, fact: str) -> tuple[int, int] | None:
    """Character span of ``fact`` inside ``body``, ignoring case and whitespace runs."""
    words = fact.split()
    if not words:
        return None
    pattern = r"\s+".join(re.escape(w) for w in words)
    m = re.search(pattern, body, flags=re.IGNORECASE)
    return (m.start(), m.end()) if m else None


def gold_record(q: dict, url_to_doc: dict[str, dict]) -> dict:
    evidence, seen = [], set()
    for e in q["evidence_list"]:
        doc = url_to_doc[e["url"]]
        span = locate_span(doc["body"], e["fact"])
        if span is None:
            raise ValueError(f"evidence fact not found in document for {q['qid']}")
        key = (doc["doc_id"], span)
        if key in seen:
            continue
        seen.add(key)
        evidence.append({
            "doc_id": doc["doc_id"], "start": span[0], "end": span[1],
            "title": e["title"], "source": e["source"],
            "published_at": e["published_at"], "fact": e["fact"],
        })
    return {
        "qid": q["qid"], "query": q["query"], "answer": q["answer"],
        "question_type": q["question_type"], "evidence": evidence,
    }


def _tokens(text: str) -> frozenset[str]:
    return frozenset(re.findall(r"[a-z0-9]+", text.lower()))


def _jaccard(a: frozenset, b: frozenset) -> float:
    return len(a & b) / len(a | b) if a | b else 0.0


def _fact_keys(q: dict) -> set[tuple[str, str]]:
    return {(e["url"], " ".join(e["fact"].lower().split())) for e in q["evidence_list"]}


def _proportional_sample(pool: list[dict], n: int, rng: random.Random) -> list[dict]:
    """Sample ``n`` questions, keeping the pool's mix of evidence counts (largest remainder)."""
    strata: dict[int, list[dict]] = defaultdict(list)
    for q in pool:
        strata[len(q["evidence_list"])].append(q)
    exact = {k: n * len(v) / len(pool) for k, v in strata.items()}
    quota = {k: int(x) for k, x in exact.items()}
    for k in sorted(exact, key=lambda k: (quota[k] - exact[k], k))[: n - sum(quota.values())]:
        quota[k] += 1
    picked: list[dict] = []
    for k in sorted(strata):
        picked += rng.sample(strata[k], quota[k])
    return picked


def select_splits(questions: list[dict], cfg: Config = CFG) -> tuple[list[dict], list[dict], dict]:
    """Pick the Evaluation set first (unbiased random sample), then a Dev set that
    shares no evidence sentence and no near-duplicate question with it."""
    rng = random.Random(cfg.seed)
    evaluation: list[dict] = []
    for qtype in QUESTION_TYPES:
        pool = [q for q in questions if q["question_type"] == qtype]
        evaluation += _proportional_sample(pool, cfg.eval_per_type, rng)

    eval_ids = {q["qid"] for q in evaluation}
    eval_facts = set().union(*(_fact_keys(q) for q in evaluation))
    eval_tokens = [_tokens(q["query"]) for q in evaluation]

    dev: list[dict] = []
    stats = {}
    for qtype in QUESTION_TYPES:
        pool = [q for q in questions if q["question_type"] == qtype and q["qid"] not in eval_ids]
        eligible = [
            q for q in pool
            if not (_fact_keys(q) & eval_facts)
            and all(_jaccard(_tokens(q["query"]), t) < cfg.near_duplicate_jaccard for t in eval_tokens)
        ]
        stats[qtype] = {"remaining": len(pool), "dev_eligible": len(eligible)}
        dev += _proportional_sample(eligible, cfg.dev_per_type, rng)
    return dev, evaluation, stats


def prepare(cfg: Config = CFG) -> dict:
    docs = load_corpus()
    url_to_doc = {d["url"]: d for d in docs}
    questions = load_questions()
    dev, evaluation, stats = select_splits(questions, cfg)

    for name, split in (("dev", dev), ("eval", evaluation)):
        write_jsonl(DATA_PROC / f"{name}_queries.jsonl",
                    [{"qid": q["qid"], "query": q["query"]} for q in split])
        write_jsonl(DATA_PROC / f"{name}_gold.jsonl",
                    [gold_record(q, url_to_doc) for q in split])

    dev_docs = {e["url"] for q in dev for e in q["evidence_list"]}
    eval_docs = {e["url"] for q in evaluation for e in q["evidence_list"]}
    summary = {
        "n_documents": len(docs),
        "n_questions_total": len(questions),
        "n_dev": len(dev),
        "n_eval": len(evaluation),
        "shared_question_ids": len({q["qid"] for q in dev} & {q["qid"] for q in evaluation}),
        "shared_evidence_sentences": len(
            set().union(*(_fact_keys(q) for q in dev)) & set().union(*(_fact_keys(q) for q in evaluation))
        ),
        "dev_evidence_docs": len(dev_docs),
        "eval_evidence_docs": len(eval_docs),
        "shared_evidence_docs": len(dev_docs & eval_docs),
        "per_type": {
            t: {
                "dataset": sum(q["question_type"] == t for q in questions),
                "dev": sum(q["question_type"] == t for q in dev),
                "eval": sum(q["question_type"] == t for q in evaluation),
                "eval_by_evidence_count": _count_by_evidence(evaluation, t),
                **stats[t],
            }
            for t in QUESTION_TYPES
        },
    }
    write_json(DATA_PROC / "split_summary.json", summary)
    return summary


def _count_by_evidence(split: list[dict], qtype: str) -> dict[str, int]:
    counts: dict[str, int] = defaultdict(int)
    for q in split:
        if q["question_type"] == qtype:
            counts[str(len(q["evidence_list"]))] += 1
    return dict(sorted(counts.items()))
