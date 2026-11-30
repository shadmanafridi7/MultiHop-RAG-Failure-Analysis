"""Run a RAG system over a split. Reads only question ids and question text."""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .config import CFG, DATA_PROC, RESULTS, Config
from .io import read_jsonl, write_json, write_jsonl

QUERY_FIELDS = {"qid", "query"}


def load_queries(split: str) -> list[dict]:
    rows = read_jsonl(DATA_PROC / f"{split}_queries.jsonl")
    for row in rows:
        extra = set(row) - QUERY_FIELDS
        if extra:
            raise ValueError(f"query file leaks non-input fields: {sorted(extra)}")
    return rows


def run_path(system: str, split: str) -> Path:
    return RESULTS / "runs" / f"{system}_{split}.jsonl"


def run(retriever, generator, split: str, cfg: Config = CFG, system: str | None = None,
        limit: int | None = None) -> Path:
    """Retrieve for every question and, if a generator is given, answer it."""
    system = system or retriever.name
    queries = load_queries(split)[:limit]
    chunks = retriever.index.chunks
    rows = []
    started = time.time()
    # Retrieval runs one question at a time on the local device ...
    for n, q in enumerate(queries, start=1):
        t0 = time.time()
        result = retriever.retrieve(q["query"])
        rows.append({"qid": q["qid"], "query": q["query"], "system": system, **result,
                     "retrieval_seconds": round(time.time() - t0, 3)})
        if n % 50 == 0 or n == len(queries):
            print(f"[{system}/{split}] retrieved {n}/{len(queries)}  {time.time() - started:.0f}s", flush=True)
    # ... while API calls are independent and run in parallel.
    if generator is not None:
        def answer(row: dict) -> dict:
            context = [chunks[i] for i in row["ranked"][: cfg.context_k]]
            t0 = time.time()
            out = generator.generate(row["query"], context)
            return {**row, **out, "generation_seconds": round(time.time() - t0, 3)}

        with ThreadPoolExecutor(max_workers=cfg.llm_workers) as pool:
            rows = list(pool.map(answer, rows))
        print(f"[{system}/{split}] generated {len(rows)} answers  {time.time() - started:.0f}s", flush=True)
    path = run_path(system, split)
    write_jsonl(path, rows)
    write_json(path.with_suffix(".config.json"),
               {"system": system, "split": split, "n": len(rows), "generated": generator is not None,
                "config": cfg.as_dict()})
    return path
