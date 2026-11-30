"""Baseline retrieval: BM25 + dense search, reciprocal rank fusion, cross-encoder re-ranking."""
from __future__ import annotations

import hashlib
import re

import numpy as np
from rank_bm25 import BM25Okapi

from .chunking import build_chunks
from .config import CFG, DATA_PROC, Config
from .data import load_corpus
from .io import read_jsonl, write_jsonl

STOPWORDS = frozenset(
    "a an and are as at be been being but by did do does for from had has have he her his how if in "
    "into is it its of on or she so such than that the their them then there these they this those to "
    "was were what when where which who whom whose will with would".split()
)


def bm25_tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS]


def top_indices(scores: np.ndarray, n: int) -> list[int]:
    """Indices of the ``n`` highest scores; ties are broken by index (deterministic)."""
    return np.argsort(-scores, kind="stable")[:n].tolist()


def rrf(rankings: list[list[int]], k: int) -> list[tuple[int, float]]:
    """Reciprocal rank fusion of several ranked id lists."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking, start=1):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))


def default_device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def build_or_load_chunks(cfg: Config = CFG) -> list[dict]:
    path = DATA_PROC / f"chunks_{cfg.chunk_tokens}_{cfg.chunk_overlap_tokens}.jsonl"
    if path.exists():
        return read_jsonl(path)
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(cfg.embed_model)

    def count(text: str) -> int:
        return len(tok.encode(text, add_special_tokens=False, verbose=False))

    chunks = build_chunks(load_corpus(), count, cfg.chunk_tokens, cfg.chunk_overlap_tokens)
    write_jsonl(path, chunks)
    return chunks


class Index:
    """Holds the chunk collection, both first-stage indexes and the re-ranker."""

    def __init__(self, cfg: Config = CFG):
        from sentence_transformers import CrossEncoder, SentenceTransformer

        self.cfg = cfg
        self.chunks = build_or_load_chunks(cfg)
        self.bm25 = BM25Okapi([bm25_tokenize(c["text"]) for c in self.chunks])
        device = default_device()
        self.embedder = SentenceTransformer(cfg.embed_model, device=device)
        self.reranker = CrossEncoder(cfg.rerank_model, device=device, max_length=512)
        self.embeddings = self._load_embeddings()
        self._scores: dict[tuple[str, int], float] = {}

    def _load_embeddings(self) -> np.ndarray:
        texts = [c["text"] for c in self.chunks]
        digest = hashlib.sha256("\x00".join(texts).encode()).hexdigest()[:16]
        path = DATA_PROC / f"embeddings_{digest}.npy"
        if path.exists():
            return np.load(path)
        emb = self.embedder.encode(texts, batch_size=64, normalize_embeddings=True,
                                   show_progress_bar=True, convert_to_numpy=True)
        np.save(path, emb)
        return emb

    # First stage -----------------------------------------------------------
    def bm25_search(self, query: str, n: int, mask: np.ndarray | None = None) -> list[int]:
        scores = np.asarray(self.bm25.get_scores(bm25_tokenize(query)), dtype=np.float64)
        return self._ranked(scores, n, mask)

    def dense_search(self, query: str, n: int, mask: np.ndarray | None = None) -> list[int]:
        q = self.embedder.encode([self.cfg.embed_query_prefix + query],
                                 normalize_embeddings=True, convert_to_numpy=True,
                                 show_progress_bar=False)[0]
        return self._ranked(self.embeddings @ q, n, mask)

    @staticmethod
    def _ranked(scores: np.ndarray, n: int, mask: np.ndarray | None) -> list[int]:
        if mask is None:
            return top_indices(scores, n)
        allowed = np.flatnonzero(mask)
        return [int(allowed[i]) for i in top_indices(scores[allowed], n)]

    def hybrid(self, query: str, mask: np.ndarray | None = None) -> dict:
        sparse = self.bm25_search(query, self.cfg.bm25_top_n, mask)
        dense = self.dense_search(query, self.cfg.dense_top_n, mask)
        fused = rrf([sparse, dense], self.cfg.rrf_k)
        return {"bm25": sparse, "dense": dense, "fused": [i for i, _ in fused]}

    # Second stage ----------------------------------------------------------
    def rerank(self, query: str, ids: list[int]) -> list[tuple[int, float]]:
        # Scores are memoised so that ablation variants do not recompute them.
        new = [i for i in ids if (query, i) not in self._scores]
        if new:
            scores = self.reranker.predict([(query, self.chunks[i]["text"]) for i in new],
                                           batch_size=64, show_progress_bar=False)
            self._scores.update({(query, i): float(s) for i, s in zip(new, scores)})
        return sorted(((i, self._scores[query, i]) for i in ids), key=lambda kv: (-kv[1], kv[0]))


class BaselineRetriever:
    name = "baseline"

    def __init__(self, index: Index):
        self.index = index

    def retrieve(self, query: str) -> dict:
        """Takes only the question text. Returns the final ranking plus diagnostics."""
        cfg = self.index.cfg
        stages = self.index.hybrid(query)
        candidates = stages["fused"][: cfg.rerank_candidates]
        ranked = self.index.rerank(query, candidates)
        return {
            "ranked": [i for i, _ in ranked],
            "scores": [round(s, 4) for _, s in ranked],
            "candidates": candidates,
            "bm25": stages["bm25"],
            "dense": stages["dense"],
            "fused": stages["fused"],
        }
