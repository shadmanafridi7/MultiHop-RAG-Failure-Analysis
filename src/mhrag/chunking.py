"""Sentence-aware chunking that remembers each chunk's character span."""
from __future__ import annotations

import re
from typing import Callable

# A boundary is a newline run, or sentence punctuation followed by whitespace and
# a likely sentence start.
_BOUNDARY = re.compile(r"\n+|(?<=[.!?])\s+(?=[\"'“‘(\[]?[A-Z0-9])|(?<=[.!?][\"”’)])\s+(?=[A-Z0-9])")


def sentence_spans(text: str) -> list[tuple[int, int]]:
    spans, start = [], 0
    for m in _BOUNDARY.finditer(text):
        if m.start() > start:
            spans.append((start, m.start()))
        start = m.end()
    if start < len(text):
        spans.append((start, len(text)))
    return [(s, e) for s, e in spans if text[s:e].strip()]


def _split_long(text: str, span: tuple[int, int], count: Callable[[str], int], budget: int):
    """Cut a sentence that exceeds the budget at word boundaries."""
    words = [(m.start() + span[0], m.end() + span[0]) for m in re.finditer(r"\S+", text[span[0]:span[1]])]
    out, first = [], 0
    used = 0
    for i, (s, e) in enumerate(words):
        n = count(text[s:e])
        if used + n > budget and i > first:
            out.append((words[first][0], words[i - 1][1]))
            first, used = i, 0
        used += n
    out.append((words[first][0], words[-1][1]))
    return out


def chunk_spans(text: str, count: Callable[[str], int], budget: int, overlap: int) -> list[tuple[int, int]]:
    """Greedily pack whole sentences into chunks of at most ``budget`` tokens.

    Consecutive chunks share trailing sentences totalling at most ``overlap`` tokens.
    """
    units: list[tuple[int, int, int]] = []
    for span in sentence_spans(text):
        n = count(text[span[0]:span[1]])
        if n <= budget:
            units.append((*span, n))
        else:
            units += [(s, e, count(text[s:e])) for s, e in _split_long(text, span, count, budget)]

    chunks: list[tuple[int, int]] = []
    i = 0
    while i < len(units):
        j, used = i, 0
        while j < len(units) and (j == i or used + units[j][2] <= budget):
            used += units[j][2]
            j += 1
        chunks.append((units[i][0], units[j - 1][1]))
        if j >= len(units):
            break
        k, carried = j, 0
        while k - 1 > i and carried + units[k - 1][2] <= overlap:
            k -= 1
            carried += units[k][2]
        i = k
    return chunks


def chunk_header(doc: dict) -> str:
    return (f"Title: {doc['title']}\nSource: {doc['source']}\n"
            f"Published: {doc['published_at'][:10]}\n")


def build_chunks(docs: list[dict], count: Callable[[str], int], budget: int, overlap: int) -> list[dict]:
    chunks = []
    for doc in docs:
        for start, end in chunk_spans(doc["body"], count, budget, overlap):
            body = doc["body"][start:end]
            chunks.append({
                "chunk_id": len(chunks), "doc_id": doc["doc_id"], "start": start, "end": end,
                "title": doc["title"], "source": doc["source"],
                "published_at": doc["published_at"], "body": body,
                "text": chunk_header(doc) + body,
            })
    return chunks
