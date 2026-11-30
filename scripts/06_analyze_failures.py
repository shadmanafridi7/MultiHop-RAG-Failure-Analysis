#!/usr/bin/env python3
"""Classify every failure in a run and export the representative cases.

    python scripts/06_analyze_failures.py --system baseline --split dev --cases
    python scripts/06_analyze_failures.py --system baseline --split eval
    python scripts/06_analyze_failures.py --system improved --split eval

``--cases`` also writes the hand-analysed cases listed in analysis/case_notes.json,
attaching the actual retrieval results, the generated answer, the oracle-context
answer and, for each missing passage, its rank when the re-ranker is given a
sub-query instead of the whole question (a counterfactual test of the cause).
"""
import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mhrag.config import ROOT, RESULTS  # noqa: E402
from mhrag.evaluate import load_gold, load_scored  # noqa: E402
from mhrag.failures import diagnose, evidence_rank  # noqa: E402
from mhrag.io import read_json, read_jsonl, write_csv, write_json  # noqa: E402
from mhrag.pipeline import run_path  # noqa: E402
from mhrag.retrieval import build_or_load_chunks  # noqa: E402

OUT = RESULTS / "failures"


def subquery_ranks(diagnoses: list[dict], gold: dict, runs: dict) -> None:
    """Annotate every evidence item with its best rank under any sub-query re-ranking."""
    from mhrag.improved import ImprovedRetriever
    from mhrag.retrieval import Index

    index = Index()
    retriever = ImprovedRetriever(index)
    for d in diagnoses:
        question = runs[d["qid"]]["query"]
        lists = []
        for sub in retriever.subqueries(question):
            found = index.hybrid(sub)["fused"][: index.cfg.rerank_candidates]
            lists.append((sub, [i for i, _ in index.rerank(sub, found)]))
        d["subqueries"] = [s for s, _ in lists]
        for item, e in zip(d["evidence"], gold[d["qid"]]["evidence"]):
            ranks = [(r, s) for s, ids in lists
                     if (r := evidence_rank(ids, e, index.chunks, index.cfg.evidence_coverage_threshold))]
            item["rank_under_subquery"], item["best_subquery"] = min(ranks) if ranks else (None, None)


def case_markdown(cases: list[dict]) -> str:
    def r(v):
        return "–" if v is None else str(v)

    out = ["# Representative baseline failure cases (Dev set)", "",
           "Ranks are 1-based positions of the first chunk covering the evidence sentence "
           "(`–` = not in that list). BM25 and dense lists hold 100 chunks, the fused list is the "
           "re-ranker's input (top 50 used), 'final' is the re-ranked order (the first 8 form the "
           "context), 'sub-query' is the rank when re-ranking against a single sub-query.", ""]
    for n, c in enumerate(cases, 1):
        out += [f"## Case {n}: {c['headline']} (`{c['qid']}`, {c['question_type']})", "",
                f"**Question.** {c['question']}", "",
                f"**Ground truth.** {c['gold_answer']}  ",
                f"**Generated answer.** {c['prediction']}  ",
                f"**With ground-truth passages (diagnostic only).** {c.get('oracle_prediction') or 'n/a'}  ",
                f"**Failure type.** `{c['failure_type'] or c['outcome']}`", "",
                "| # | Required evidence (source, date) | In context | BM25 | Dense | Fused | Final | Sub-query |",
                "|---|---|---|---|---|---|---|---|"]
        for i, e in enumerate(c["evidence"], 1):
            fact = e["fact"].replace("|", "\\|")
            out.append(f"| {i} | {e['source']}, {e['published']}: “{fact}” | "
                       f"{'yes' if e['in_context'] else '**no**'} | {r(e['rank_bm25'])} | {r(e['rank_dense'])} | "
                       f"{r(e['rank_fused'])} | {r(e['rank_final'])} | {r(e.get('rank_under_subquery'))} |")
        out += ["", "**Retrieved context (top 8).**", ""]
        for x in c["context"]:
            out.append(f"{x['rank']}. doc {x['doc_id']} · {x['source']} · {x['published']} · {x['title']} "
                       f"(score {x['score']:.2f})")
        out += ["", f"**Underlying cause.** {c['cause']}", ""]
    return "\n".join(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--system", default="baseline")
    parser.add_argument("--split", choices=("dev", "eval"), default="dev")
    parser.add_argument("--cases", action="store_true")
    args = parser.parse_args()

    chunks = build_or_load_chunks()
    gold = load_gold(args.split)
    runs = {r["qid"]: r for r in read_jsonl(run_path(args.system, args.split))}
    scored = {s["qid"]: s for s in load_scored(args.system, args.split, chunks)}
    diagnoses = [diagnose(runs[q], gold[q], scored[q], chunks) for q in gold]

    stem = f"{args.system}_{args.split}"
    flat = [{k: v for k, v in d.items() if k not in ("evidence", "context")} for d in diagnoses]
    write_csv(OUT / f"failures_{stem}.csv", flat)

    summary = Counter((d["question_type"], d["outcome"], d["failure_type"]) for d in diagnoses)
    rows = [{"question_type": t, "outcome": o, "failure_type": f, "questions": n}
            for (t, o, f), n in sorted(summary.items())]
    write_csv(OUT / f"failure_summary_{stem}.csv", rows)

    stages = Counter(e["missing_stage"] for d in diagnoses for e in d["evidence"] if not e["in_context"])
    answerable = [d for d in diagnoses if d["n_evidence"]]
    stats = {
        "outcomes": Counter(d["outcome"] for d in diagnoses),
        "failure_types": Counter(d["failure_type"] for d in diagnoses if d["failure_type"]),
        "missing_evidence_sentences_by_stage": stages,
        "evidence_sentences_total": sum(d["n_evidence"] for d in diagnoses),
        "answerable_questions": len(answerable),
        "mean_distinct_docs_in_context": sum(d["distinct_docs_in_context"] for d in answerable) / len(answerable),
        "questions_with_one_doc_filling_5_or_more_slots":
            sum(d["max_chunks_from_one_doc"] >= 5 for d in answerable),
    }
    write_json(OUT / f"failure_stats_{stem}.json", stats)
    print(stem)
    for key, value in stats.items():
        print(f"  {key}: {dict(value) if isinstance(value, Counter) else value}")

    if args.cases:
        notes = read_json(ROOT / "analysis" / "case_notes.json")
        oracle_path = RESULTS / f"oracle_diagnostic_{args.split}.csv"
        oracle = {}
        if oracle_path.exists():
            with open(oracle_path, encoding="utf-8") as f:
                oracle = {row["qid"]: row["oracle_prediction"] for row in csv.DictReader(f)}
        by_id = {d["qid"]: d for d in diagnoses}
        subquery_ranks(diagnoses, gold, runs)
        # Counterfactual over the whole split: of the sentences lost to crowding,
        # how many would a sub-query re-ranking place within the context size?
        lost = [e for d in diagnoses for e in d["evidence"]
                if e.get("missing_stage") == "R1_document_crowded_out"]
        counterfactual = {
            "R1_sentences": len(lost),
            "in_top8_under_some_subquery": sum(1 for e in lost if (e["rank_under_subquery"] or 99) <= 8),
            "in_top3_under_some_subquery": sum(1 for e in lost if (e["rank_under_subquery"] or 99) <= 3),
        }
        stats["subquery_counterfactual"] = counterfactual
        write_json(OUT / f"failure_stats_{stem}.json", stats)
        print(f"  subquery_counterfactual: {counterfactual}")
        cases = []
        for note in notes:
            d = by_id[note["qid"]]
            cases.append({**d, "oracle_prediction": oracle.get(note["qid"]),
                          "headline": note["headline"], "cause": note["cause"]})
        write_json(RESULTS / "representative_failure_cases.json", cases)
        (RESULTS / "representative_failure_cases.md").write_text(case_markdown(cases), encoding="utf-8")
        write_csv(RESULTS / "representative_failure_cases.csv", [
            {"qid": c["qid"], "question_type": c["question_type"], "headline": c["headline"],
             "question": c["question"], "ground_truth": c["gold_answer"], "generated_answer": c["prediction"],
             "oracle_context_answer": c["oracle_prediction"] or "", "failure_type": c["failure_type"],
             "required_evidence": " || ".join(
                 f"[{'hit' if e['in_context'] else e['missing_stage']}] {e['source']} {e['published']}: {e['fact']}"
                 for e in c["evidence"]),
             "retrieved_top8": " || ".join(
                 f"{x['rank']}. {x['source']} {x['published']}: {x['title']}" for x in c["context"]),
             "underlying_cause": c["cause"]} for c in cases])
        print(f"  wrote {len(cases)} representative cases")
