#!/usr/bin/env python3
"""Select Dev / Evaluation questions, chunk the corpus and build the indexes."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mhrag.data import prepare  # noqa: E402
from mhrag.retrieval import Index  # noqa: E402

if __name__ == "__main__":
    print(json.dumps(prepare(), indent=2))
    index = Index()
    words = [len(c["body"].split()) for c in index.chunks]
    print(f"chunks: {len(index.chunks)}  mean words per chunk: {sum(words) / len(words):.0f}")
    print(f"embedding matrix: {index.embeddings.shape}")
