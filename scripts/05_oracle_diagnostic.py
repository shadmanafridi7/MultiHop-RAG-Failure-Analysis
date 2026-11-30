#!/usr/bin/env python3
"""ANALYSIS ONLY: answer answerable questions with the ground-truth passages as context.

This is not part of either system. It separates generation errors from retrieval
errors: if the model still fails when handed exactly the right passages, the
failure is not caused by retrieval.

    python scripts/05_oracle_diagnostic.py --split dev
"""
import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mhrag.config import CFG, RESULTS  # noqa: E402
from mhrag.evaluate import load_gold  # noqa: E402
from mhrag.generation import DeepSeekGenerator  # noqa: E402
from mhrag.io import write_csv  # noqa: E402
from mhrag.metrics import answer_correct, covered_fraction, is_abstention  # noqa: E402
from mhrag.retrieval import build_or_load_chunks  # noqa: E402


def gold_chunks(gold: dict, chunks: list[dict]) -> list[dict]:
    """For each evidence sentence, the chunk covering most of it (no duplicates)."""
    picked: dict[int, dict] = {}
    for e in gold["evidence"]:
        same_doc = [c for c in chunks if c["doc_id"] == e["doc_id"]]
        best = max(same_doc, key=lambda c: covered_fraction(e, [c]))
        picked[best["chunk_id"]] = best
    return list(picked.values())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("dev", "eval"), default="dev")
    args = parser.parse_args()
    chunks = build_or_load_chunks()
    gold = [g for g in load_gold(args.split).values() if g["evidence"]]
    generator = DeepSeekGenerator()

    def run(g: dict) -> dict:
        context = gold_chunks(g, chunks)
        answer = generator.generate(g["query"], context)["answer"]
        return {"qid": g["qid"], "question_type": g["question_type"], "question": g["query"],
                "gold_answer": g["answer"], "oracle_prediction": answer,
                "oracle_correct": int(answer_correct(answer, g["answer"])),
                "oracle_abstained": int(is_abstention(answer)), "oracle_chunks": len(context)}

    with ThreadPoolExecutor(max_workers=CFG.llm_workers) as pool:
        rows = list(pool.map(run, gold))
    write_csv(RESULTS / f"oracle_diagnostic_{args.split}.csv", rows)
    print(generator.cost_summary())
    for qtype in sorted({r["question_type"] for r in rows}):
        group = [r for r in rows if r["question_type"] == qtype]
        print(f"{qtype:<18} oracle accuracy {sum(r['oracle_correct'] for r in group) / len(group):.3f} "
              f"abstained {sum(r['oracle_abstained'] for r in group)}/{len(group)}")
    for r in rows:
        if not r["oracle_correct"]:
            print(r["qid"], r["question_type"][:4], r["gold_answer"], "|", r["oracle_prediction"])
