"""All paths and experiment settings in one place."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROC = ROOT / "data" / "processed"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"

QUESTION_TYPES = ("inference_query", "comparison_query", "temporal_query", "null_query")


@dataclass(frozen=True)
class Config:
    # Question selection
    seed: int = 42
    eval_per_type: int = 60
    dev_per_type: int = 20
    near_duplicate_jaccard: float = 0.6

    # Chunking (token counts use the embedding model's tokenizer)
    chunk_tokens: int = 200
    chunk_overlap_tokens: int = 50

    # Models (local directories created by scripts/00_download.py)
    embed_model: str = str(MODELS / "bge-small-en-v1.5")
    rerank_model: str = str(MODELS / "ms-marco-MiniLM-L6-v2")
    llm_model: str = "deepseek-flash"  # DeepSeek API model id
    llm_base_url: str = "https://api.deepseek.com"
    llm_workers: int = 8  # parallel API requests
    # Cost guard: a single process refuses to send more than this many new (uncached) requests.
    llm_max_new_calls: int = 600
    # USD per million tokens (DeepSeek pricing page, 2026-11-26): off-peak; peak hours cost double.
    price_input_miss: float = 0.15
    price_input_hit: float = 0.003
    price_output: float = 0.60
    embed_query_prefix: str = "Represent this sentence for searching relevant passages: "

    # Retrieval
    bm25_top_n: int = 100
    dense_top_n: int = 100
    rrf_k: int = 60
    rerank_candidates: int = 50
    context_k: int = 8
    report_ks: tuple[int, ...] = (2, 4, 6, 8, 10)

    # Improved system (variant chosen on the Dev set, see scripts/04_ablation.py)
    decompose_max_tokens: int = 160

    # Generation
    max_new_tokens: int = 32

    # Evaluation
    evidence_coverage_threshold: float = 0.5
    bootstrap_samples: int = 10_000

    def as_dict(self) -> dict:
        d = asdict(self)
        for key in ("embed_model", "rerank_model"):
            d[key] = str(Path(d[key]).relative_to(ROOT))
        return d


CFG = Config()
