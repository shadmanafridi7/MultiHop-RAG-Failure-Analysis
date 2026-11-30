#!/usr/bin/env python3
"""Score finished runs and write the metric tables.

    python scripts/03_evaluate.py --split dev
    python scripts/03_evaluate.py --split eval --systems baseline improved
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mhrag.config import CFG, RESULTS  # noqa: E402
from mhrag.evaluate import compare, load_scored, summarize  # noqa: E402
from mhrag.io import write_csv, write_json  # noqa: E402
from mhrag.pipeline import run_path  # noqa: E402
from mhrag.retrieval import build_or_load_chunks  # noqa: E402

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("dev", "eval"), required=True)
    parser.add_argument("--systems", nargs="+", default=["baseline", "improved"])
    args = parser.parse_args()

    chunks = build_or_load_chunks()
    scored, summary = {}, []
    for system in args.systems:
        if not run_path(system, args.split).exists():
            print(f"skipping {system}: no run for {args.split}")
            continue
        scored[system] = load_scored(system, args.split, chunks)
        write_csv(RESULTS / f"per_question_{system}_{args.split}.csv", scored[system])
        summary += [{"system": system, "split": args.split, **row} for row in summarize(scored[system])]
    write_csv(RESULTS / f"metrics_{args.split}.csv", summary)
    write_json(RESULTS / f"metrics_{args.split}.json", {"config": CFG.as_dict(), "metrics": summary})

    names = list(scored)
    if len(names) >= 2:
        base = names[0]
        for other in names[1:]:
            table = compare(scored[base], scored[other])
            stem = f"comparison_{args.split}_{base}_vs_{other}"
            write_csv(RESULTS / f"{stem}.csv", table)
            print(f"\n{base} vs {other} ({args.split})")
            for r in table:
                if r["scope"] in ("all", "answerable", "unanswerable") or r["metric"] == "accuracy":
                    print(f"  {r['scope']:<17} {r['metric']:<24} {r['baseline']:.3f} -> {r['improved']:.3f} "
                          f"({r['difference']:+.3f}, CI [{r['ci95_low']:+.3f}, {r['ci95_high']:+.3f}])")
    else:
        for r in summary:
            if r["metric"].startswith(("recall@", "complete@", "accuracy", "null_", "false_", "abstention")):
                print(f"  {r['scope']:<22} {r['metric']:<24} {r['value']:.3f}  n={r['n']}")
