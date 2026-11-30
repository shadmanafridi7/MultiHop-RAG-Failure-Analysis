"""Join system outputs with ground truth and compute every reported metric."""
from __future__ import annotations

from .config import CFG, DATA_PROC, QUESTION_TYPES, Config
from .io import read_jsonl
from .metrics import (answer_correct, bootstrap_diff_ci, evidence_hits, is_abstention,
                      mcnemar_exact, recall_and_completeness)
from .pipeline import run_path


def load_gold(split: str) -> dict[str, dict]:
    return {g["qid"]: g for g in read_jsonl(DATA_PROC / f"{split}_gold.jsonl")}


def score_run(rows: list[dict], gold: dict[str, dict], chunks: list[dict], cfg: Config = CFG) -> list[dict]:
    """One flat record per question."""
    if {r["qid"] for r in rows} != set(gold):
        raise ValueError("run and ground truth cover different questions")
    scored = []
    for r in rows:
        g = gold[r["qid"]]
        rec = {
            "qid": r["qid"], "system": r["system"], "question_type": g["question_type"],
            "question": g["query"], "gold_answer": g["answer"], "n_evidence": len(g["evidence"]),
        }
        if g["evidence"]:
            for k in cfg.report_ks:
                top = [chunks[i] for i in r["ranked"][:k]]
                hits = evidence_hits(g["evidence"], top, cfg.evidence_coverage_threshold)
                recall, complete = recall_and_completeness(hits)
                rec[f"recall@{k}"] = round(recall, 4)
                rec[f"complete@{k}"] = int(complete)
                strict = evidence_hits(g["evidence"], top, 1.0)
                rec[f"recall_strict@{k}"] = round(sum(strict) / len(strict), 4)
                rec[f"complete_strict@{k}"] = int(all(strict))
                docs = {c["doc_id"] for c in top}
                need = {e["doc_id"] for e in g["evidence"]}
                rec[f"doc_recall@{k}"] = round(len(need & docs) / len(need), 4)
        if "answer" in r:
            rec["prediction"] = r["answer"]
            rec["correct"] = int(answer_correct(r["answer"], g["answer"]))
            rec["abstained"] = int(is_abstention(r["answer"]))
        scored.append(rec)
    return scored


def _mean(xs) -> float | None:
    xs = list(xs)
    return sum(xs) / len(xs) if xs else None


def summarize(scored: list[dict], cfg: Config = CFG) -> list[dict]:
    """Long-format table: one row per (scope, metric)."""
    answerable = [s for s in scored if s["n_evidence"]]
    unanswerable = [s for s in scored if not s["n_evidence"]]
    out: list[dict] = []

    def add(scope: str, metric: str, values):
        values = list(values)
        if values:
            out.append({"scope": scope, "metric": metric, "value": round(_mean(values), 4), "n": len(values)})

    scopes = [("answerable", answerable)] + [
        (t, [s for s in answerable if s["question_type"] == t])
        for t in QUESTION_TYPES if t != "null_query"
    ]
    for scope, group in scopes:
        for k in cfg.report_ks:
            for m in ("recall", "complete", "recall_strict", "complete_strict", "doc_recall"):
                add(scope, f"{m}@{k}", (s[f"{m}@{k}"] for s in group))
    if scored and "correct" in scored[0]:
        add("all", "accuracy", (s["correct"] for s in scored))
        add("answerable", "accuracy", (s["correct"] for s in answerable))
        for t in QUESTION_TYPES:
            add(t, "accuracy", (s["correct"] for s in scored if s["question_type"] == t))
        k = cfg.context_k
        add("complete_retrieval", "accuracy", (s["correct"] for s in answerable if s[f"complete@{k}"]))
        add("incomplete_retrieval", "accuracy", (s["correct"] for s in answerable if not s[f"complete@{k}"]))
        add("unanswerable", "null_abstention_recall", (s["abstained"] for s in unanswerable))
        add("answerable", "false_abstention_rate", (s["abstained"] for s in answerable))
        abstained = [s for s in scored if s["abstained"]]
        add("all", "abstention_precision", (int(not s["n_evidence"]) for s in abstained))
        tp = sum(1 for s in abstained if not s["n_evidence"])
        if unanswerable:
            denom = len(abstained) + len(unanswerable)
            out.append({"scope": "all", "metric": "abstention_f1",
                        "value": round(2 * tp / denom, 4) if denom else 0.0, "n": len(scored)})
    return out


def compare(base: list[dict], new: list[dict], cfg: Config = CFG) -> list[dict]:
    """Paired comparison on the same questions: difference, bootstrap CI, McNemar test."""
    by_id = {s["qid"]: s for s in new}
    pairs = [(a, by_id[a["qid"]]) for a in base]
    answerable = [(a, b) for a, b in pairs if a["n_evidence"]]
    unanswerable = [(a, b) for a, b in pairs if not a["n_evidence"]]
    specs: list[tuple[str, str, list, str]] = []
    for k in cfg.report_ks:
        specs.append(("answerable", f"recall@{k}", answerable, f"recall@{k}"))
        specs.append(("answerable", f"complete@{k}", answerable, f"complete@{k}"))
    k = cfg.context_k
    for t in QUESTION_TYPES:
        group = [(a, b) for a, b in answerable if a["question_type"] == t]
        if group:
            specs.append((t, f"recall@{k}", group, f"recall@{k}"))
            specs.append((t, f"complete@{k}", group, f"complete@{k}"))
    if pairs and "correct" in pairs[0][0]:
        specs.append(("all", "accuracy", pairs, "correct"))
        specs.append(("answerable", "accuracy", answerable, "correct"))
        for t in QUESTION_TYPES:
            specs.append((t, "accuracy", [(a, b) for a, b in pairs if a["question_type"] == t], "correct"))
        specs.append(("unanswerable", "null_abstention_recall", unanswerable, "abstained"))
        specs.append(("answerable", "false_abstention_rate", answerable, "abstained"))

    out = []
    for scope, metric, group, key in specs:
        if not group:
            continue
        a = [x[key] for x, _ in group]
        b = [y[key] for _, y in group]
        diff, lo, hi = bootstrap_diff_ci(a, b, cfg.bootstrap_samples, cfg.seed)
        row = {
            "scope": scope, "metric": metric, "n": len(group),
            "baseline": round(_mean(a), 4), "improved": round(_mean(b), 4),
            "difference": round(diff, 4), "ci95_low": round(lo, 4), "ci95_high": round(hi, 4),
        }
        if all(v in (0, 1) for v in a + b):
            gained, lost, p = mcnemar_exact([bool(v) for v in a], [bool(v) for v in b])
            # "gained" counts questions where the value went from 0 to 1.
            row.update({"gained": gained, "lost": lost, "mcnemar_p": round(p, 5)})
        out.append(row)
    return out


def load_scored(system: str, split: str, chunks: list[dict], cfg: Config = CFG) -> list[dict]:
    return score_run(read_jsonl(run_path(system, split)), load_gold(split), chunks, cfg)
