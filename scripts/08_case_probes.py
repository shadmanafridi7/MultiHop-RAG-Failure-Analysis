#!/usr/bin/env python3
"""ANALYSIS ONLY: test the proposed cause of individual Dev failure cases.

Each probe gives the model the ground-truth passages (as in the oracle
diagnostic) and changes exactly one thing that the case analysis blames. If the
answer becomes correct, the explanation is supported; otherwise it is not.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from importlib import import_module  # noqa: E402

from mhrag.config import RESULTS  # noqa: E402
from mhrag.data import load_corpus  # noqa: E402
from mhrag.evaluate import load_gold  # noqa: E402
from mhrag.generation import DeepSeekGenerator  # noqa: E402
from mhrag.io import write_json  # noqa: E402
from mhrag.metrics import answer_correct  # noqa: E402
from mhrag.retrieval import build_or_load_chunks  # noqa: E402

gold_chunks = import_module("05_oracle_diagnostic").gold_chunks


def with_full_timestamp(chunk: dict, docs: list[dict]) -> dict:
    full = docs[chunk["doc_id"]]["published_at"]
    return {**chunk, "text": chunk["text"].replace(f"Published: {full[:10]}", f"Published: {full}", 1)}


def with_preceding_text(chunk: dict, docs: list[dict], marker: str) -> dict:
    """Extend a chunk backwards to the paragraph that contains ``marker``."""
    body = docs[chunk["doc_id"]]["body"]
    at = body.rfind(marker, 0, chunk["start"] + 1)
    if at < 0:
        return chunk
    start = body.rfind("\n", 0, at) + 1
    header = chunk["text"][: len(chunk["text"]) - len(chunk["body"])]
    return {**chunk, "text": header + body[start: chunk["end"]]}


if __name__ == "__main__":
    docs, chunks, gold = load_corpus(), build_or_load_chunks(), load_gold("dev")
    generator = DeepSeekGenerator()
    probes = [
        ("q2290", "chunk headers show the full publication time",
         lambda c: with_full_timestamp(c, docs)),
        ("q2278", "the text naming Synapse is restored in front of the evidence chunk",
         lambda c: with_preceding_text(c, docs, "Synapse")),
    ]
    results = []
    for qid, change, transform in probes:
        g = gold[qid]
        base = gold_chunks(g, chunks)
        changed = [transform(c) for c in base]
        before = generator.generate(g["query"], base)["answer"]
        after = generator.generate(g["query"], changed)["answer"]
        results.append({
            "qid": qid, "change": change, "gold_answer": g["answer"],
            "contexts_differ": [c["text"] for c in base] != [c["text"] for c in changed],
            "answer_with_original_passages": before, "answer_after_change": after,
            "correct_after_change": answer_correct(after, g["answer"]),
        })
        print(results[-1])
    write_json(RESULTS / "case_probes.json", results)
    print(generator.cost_summary())
