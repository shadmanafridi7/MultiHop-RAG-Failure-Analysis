#!/usr/bin/env python3
"""Retrieval-only comparison of every design variant.

Run on the Dev set to choose the improved system. Running it on the Evaluation
set afterwards is a secondary analysis and must not feed back into the design.
The only API calls are the query decompositions (cached).

    python scripts/04_ablation.py --split dev
"""
import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mhrag.config import CFG, RESULTS  # noqa: E402
from mhrag.evaluate import load_gold, score_run, summarize  # noqa: E402
from mhrag.generation import DeepSeekGenerator  # noqa: E402
from mhrag.improved import ImprovedRetriever  # noqa: E402
from mhrag.io import write_csv  # noqa: E402
from mhrag.pipeline import load_queries  # noqa: E402
from mhrag.retrieval import BaselineRetriever, Index  # noqa: E402


class FirstStage:
    """Diagnostic: a single first-stage ranking with no re-ranker."""

    def __init__(self, index: Index, key: str):
        self.base, self.key = BaselineRetriever(index), key

    def retrieve(self, query: str) -> dict:
        stages = self.base.index.hybrid(query)
        return {"ranked": stages[self.key][: max(CFG.report_ks)]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("dev", "eval"), required=True)
    args = parser.parse_args()
    index = Index()
    llm = DeepSeekGenerator()

    def variant(**kwargs):
        return ImprovedRetriever(index, llm=llm, **kwargs)

    variants = {
        "bm25_only": FirstStage(index, "bm25"),
        "dense_only": FirstStage(index, "dense"),
        "hybrid_no_rerank": FirstStage(index, "fused"),
        "baseline": BaselineRetriever(index),
        "doc_cap_1": variant(decompose=False, source_filter=False, doc_cap=1),
        "doc_cap_2": variant(decompose=False, source_filter=False, doc_cap=2),
        "doc_cap_3": variant(decompose=False, source_filter=False, doc_cap=3),
        "source_quota_cap_2": variant(decompose=False, source_filter=True, doc_cap=2),
        "decompose_no_rerank": variant(rerank=False),
        "decompose": variant(),  # <- selected as the improved system
        "decompose_source": variant(source_filter=True),
        "decompose_cap_2": variant(doc_cap=2),
        "decompose_source_cap_1": variant(source_filter=True, doc_cap=1),
        "decompose_source_cap_2": variant(source_filter=True, doc_cap=2),
        "decompose_source_cap_3": variant(source_filter=True, doc_cap=3),
    }

    queries = load_queries(args.split)
    gold = load_gold(args.split)
    # Fetch all decompositions up front, in parallel.
    with ThreadPoolExecutor(max_workers=CFG.llm_workers) as pool:
        list(pool.map(variants["decompose"].subqueries, [q["query"] for q in queries]))
    print(llm.cost_summary())

    table = []
    for name, retriever in variants.items():
        rows = [{"qid": q["qid"], "system": name, "ranked": retriever.retrieve(q["query"])["ranked"]}
                for q in queries]
        summary = summarize(score_run(rows, gold, index.chunks))
        wanted = {f"{m}@{k}" for m in ("recall", "complete", "doc_recall") for k in CFG.report_ks}
        wanted |= {f"complete_strict@{CFG.context_k}", f"recall_strict@{CFG.context_k}"}
        table += [{"split": args.split, "variant": name, **r} for r in summary if r["metric"] in wanted]
        at_k = {r["metric"]: r["value"] for r in summary if r["scope"] == "answerable"}
        k = CFG.context_k
        print(f"{name:<24} recall@{k} {at_k[f'recall@{k}']:.3f}  complete@{k} {at_k[f'complete@{k}']:.3f}  "
              f"recall@4 {at_k['recall@4']:.3f}  complete@10 {at_k['complete@10']:.3f}", flush=True)
    write_csv(RESULTS / f"ablation_{args.split}.csv", table)
