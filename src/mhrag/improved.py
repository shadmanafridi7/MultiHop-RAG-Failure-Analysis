"""Improvement for multi-document evidence loss at the re-ranking stage.

The baseline re-ranker scores every chunk against the whole compound question and
keeps the best K, so chunks of the single best-matching article fill the context.

The selected system (``decompose``): an LLM splits the question into one search
query per article or claim; each sub-query is retrieved and re-ranked on its own;
the final context takes the sub-query rankings in round-robin order.

Two further ideas were implemented and then rejected on the Dev set. They remain
as switches so the ablation can be reproduced:

source_filter  a sub-query that names a news source (from corpus metadata) only
               searches that source.
doc_cap        at most ``doc_cap`` chunks per document in the final context.

Only the question text and corpus metadata are used. Context size, chunking,
retrieval models, answer model and answer prompt are the same as in the baseline.
"""
from __future__ import annotations

import re
from collections import Counter

import numpy as np

from .generation import DeepSeekGenerator
from .retrieval import BaselineRetriever, Index

DECOMPOSE_SYSTEM = "You turn a complex question into search queries for a news archive."

DECOMPOSE_TEMPLATE = """The question below combines facts from two to four different news articles. Write one search query for each article or claim it refers to.

Rules:
- One query per line, at most 4 lines, no numbering and no other text.
- Each query must stand on its own: keep that claim's news source name, date, people, organisations and topic.
- Do not answer the question and do not add facts that are not in it.

Question: Did The Daily Ledger report rising sales at Acme Robotics before Harbor Times reported on March 3, 2022 that Acme Robotics was closing a factory?
Queries:
The Daily Ledger Acme Robotics rising sales
Harbor Times March 3, 2022 Acme Robotics closing a factory

Question: Who is the executive, profiled by Circuit Weekly for founding a drone start-up and reported by Harbor Times to have resigned from a university board?
Queries:
Circuit Weekly executive who founded a drone start-up
Harbor Times executive resigns from university board

Question: {question}
Queries:"""

MAX_SUBQUERIES = 4


def parse_subqueries(text: str, limit: int = MAX_SUBQUERIES) -> list[str]:
    out: list[str] = []
    for line in text.splitlines():
        line = re.sub(r"^\s*(?:[-*•]|\d+[.)]|queries:)\s*", "", line, flags=re.IGNORECASE).strip()
        if line and line.lower() not in (q.lower() for q in out):
            out.append(line)
    return out[:limit]


class SourceMatcher:
    """Finds corpus source names mentioned in a piece of text.

    A full name ("The Independent - Life and Style") selects that source. A bare
    outlet name ("The Independent") selects all of the outlet's sections.
    """

    def __init__(self, sources: set[str]):
        self.full = sorted(sources, key=len, reverse=True)
        self.heads: dict[str, set[str]] = {}
        for s in sources:
            self.heads.setdefault(re.split(r"\s+[-|]\s+", s)[0], set()).add(s)

    @staticmethod
    def _pattern(name: str) -> str:
        return r"(?<![A-Za-z0-9])" + re.escape(name) + r"(?![A-Za-z0-9])"

    def match(self, text: str) -> set[str]:
        found: set[str] = set()
        for name in self.full:  # longest first, so a full name is consumed before its head
            text, n = re.subn(self._pattern(name), " ", text, flags=re.IGNORECASE if " " in name else 0)
            if n:
                found.add(name)
        for head in sorted(self.heads, key=len, reverse=True):
            text, n = re.subn(self._pattern(head), " ", text, flags=re.IGNORECASE if " " in head else 0)
            if n:
                found |= self.heads[head]
        return found


def interleave(lists: list[list[int]], fallback: list[int], doc_of, doc_cap: int | None, size: int) -> list[int]:
    """Round-robin over ``lists``, skipping duplicates and over-represented documents;
    then top up from ``fallback``, relaxing the cap only if nothing else is left."""
    chosen: list[int] = []
    taken: set[int] = set()
    per_doc: Counter = Counter()

    def add(i: int, capped: bool) -> bool:
        if i in taken or (capped and doc_cap is not None and per_doc[doc_of(i)] >= doc_cap):
            return False
        chosen.append(i)
        taken.add(i)
        per_doc[doc_of(i)] += 1
        return True

    iterators = [iter(x) for x in lists]
    progressed = True
    while len(chosen) < size and progressed:
        progressed = False
        for it in iterators:
            if len(chosen) >= size:
                break
            for i in it:
                if add(i, capped=True):
                    progressed = True
                    break
    for capped in (True, False):
        for i in fallback:
            if len(chosen) >= size:
                return chosen
            add(i, capped)
    return chosen


class ImprovedRetriever:
    name = "improved"

    def __init__(self, index: Index, llm: DeepSeekGenerator | None = None, decompose: bool = True,
                 source_filter: bool = False, doc_cap: int | None = None, rerank: bool = True):
        self.index = index
        self.baseline = BaselineRetriever(index)
        self.llm = llm or (DeepSeekGenerator() if decompose else None)
        self.decompose = decompose
        self.source_filter = source_filter
        self.doc_cap = doc_cap
        self.rerank = rerank
        self.matcher = SourceMatcher({c["source"] for c in index.chunks})
        self.sources = np.array([c["source"] for c in index.chunks])

    def subqueries(self, query: str) -> list[str]:
        reply = self.llm.complete(DECOMPOSE_SYSTEM, DECOMPOSE_TEMPLATE.format(question=query),
                                  self.index.cfg.decompose_max_tokens)
        return parse_subqueries(reply["text"])

    def _plan(self, query: str) -> list[tuple[str, set[str]]]:
        """(search text, allowed sources) pairs; an empty source set means no filter."""
        if self.decompose:
            return [(s, self.matcher.match(s) if self.source_filter else set())
                    for s in self.subqueries(query)]
        if self.source_filter:  # no LLM: one search per source named in the question
            named = sorted(self.matcher.match(query))
            return [(query, {s}) for s in named]
        return []

    def retrieve(self, query: str) -> dict:
        cfg = self.index.cfg
        base = self.baseline.retrieve(query)
        plan = self._plan(query)
        lists, candidates = [], list(base["candidates"])
        for text, allowed in plan:
            mask = np.isin(self.sources, sorted(allowed)) if allowed else None
            found = self.index.hybrid(text, mask)["fused"][: cfg.rerank_candidates]
            lists.append([i for i, _ in self.index.rerank(text, found)] if self.rerank else found)
            candidates += found
        size = max(cfg.report_ks)
        fallback = base["ranked"]
        ranked = interleave(lists or [fallback], fallback, lambda i: self.index.chunks[i]["doc_id"],
                            self.doc_cap, size)
        return {
            "ranked": ranked,
            "candidates": list(dict.fromkeys(candidates)),
            "bm25": base["bm25"], "dense": base["dense"], "fused": base["fused"],
            "subqueries": [{"query": t, "sources": sorted(a)} for t, a in plan],
        }
