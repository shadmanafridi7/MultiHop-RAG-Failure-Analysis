#!/usr/bin/env python3
"""Run one system on one split.

    python scripts/02_run.py --system baseline --split dev
    python scripts/02_run.py --system improved --split eval
    python scripts/02_run.py --system baseline --split dev --retrieval-only   # no API calls
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mhrag import pipeline  # noqa: E402
from mhrag.generation import DeepSeekGenerator  # noqa: E402
from mhrag.retrieval import Index  # noqa: E402
from mhrag.systems import SYSTEMS  # noqa: E402

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--system", choices=sorted(SYSTEMS), required=True)
    parser.add_argument("--split", choices=("dev", "eval"), required=True)
    parser.add_argument("--retrieval-only", action="store_true")
    parser.add_argument("--limit", type=int, help="only the first N questions (smoke test)")
    args = parser.parse_args()

    generator = None if args.retrieval_only else DeepSeekGenerator()
    name = args.system
    if args.retrieval_only:
        name += "_retrieval"
    if args.limit:
        name += f"_first{args.limit}"
    retriever = SYSTEMS[args.system](Index())
    path = pipeline.run(retriever, generator, args.split, system=name, limit=args.limit)
    if generator is not None:
        print(generator.cost_summary())
    print(f"wrote {path}")
