"""Fast tests that need no model downloads."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mhrag.chunking import chunk_spans, sentence_spans  # noqa: E402
from mhrag.data import locate_span  # noqa: E402
from mhrag.improved import SourceMatcher, interleave, parse_subqueries  # noqa: E402
from mhrag.metrics import (answer_correct, covered_fraction, evidence_hits, is_abstention,  # noqa: E402
                           mcnemar_exact, recall_and_completeness)
from mhrag.retrieval import rrf  # noqa: E402


def words(text):
    return len(text.split())


def chunk(doc, start, end):
    return {"doc_id": doc, "start": start, "end": end}


def test_chunks_cover_text_respect_budget_and_overlap():
    text = " ".join(f"Sentence number {i} has exactly six." for i in range(30))
    spans = chunk_spans(text, words, budget=20, overlap=7)
    assert spans[0][0] == 0 and spans[-1][1] == len(text)
    assert all(words(text[s:e]) <= 20 for s, e in spans)
    for (s1, e1), (s2, e2) in zip(spans, spans[1:]):
        assert s1 < s2 < e1 < e2  # progresses, and neighbours share a sentence


def test_long_sentence_is_split():
    text = "word " * 100
    spans = chunk_spans(text.strip(), words, budget=30, overlap=5)
    assert len(spans) == 4 and all(words(text[s:e]) <= 30 for s, e in spans)


def test_sentence_split_on_newline_and_punctuation():
    text = 'He said "Stop." Then left.\n\nNew paragraph'
    assert [text[s:e] for s, e in sentence_spans(text)] == ['He said "Stop."', "Then left.", "New paragraph"]


def test_locate_span_ignores_case_and_whitespace():
    body = "Intro.\n\nThe  Quick\nbrown fox."
    s, e = locate_span(body, "the quick brown fox.")
    assert body[s:e] == "The  Quick\nbrown fox."
    assert locate_span(body, "slow fox") is None


def test_coverage_uses_union_of_same_document_chunks():
    ev = {"doc_id": 1, "start": 100, "end": 200}
    assert covered_fraction(ev, [chunk(1, 0, 150), chunk(1, 130, 180)]) == pytest.approx(0.8)
    assert covered_fraction(ev, [chunk(2, 0, 500)]) == 0
    assert evidence_hits([ev], [chunk(1, 150, 300)], 0.5) == [True]
    assert evidence_hits([ev], [chunk(1, 151, 300)], 0.5) == [False]


def test_recall_and_completeness():
    assert recall_and_completeness([True, False, True, True]) == (0.75, False)
    assert recall_and_completeness([True, True]) == (1.0, True)
    with pytest.raises(ValueError):
        recall_and_completeness([])


@pytest.mark.parametrize("pred,gold,expected", [
    ("Yes", "Yes", True),
    ("yes.", "Yes", True),
    ("No, they differ.", "no", True),
    ("Yes", "no", False),
    ("Consistent", "Yes", True),
    ("Yes", "Consistent", True),
    ("Inconsistent", "Consistent", False),
    ("Sam Bankman-Fried", "Sam Bankman-Fried", True),
    ("The individual is Sam Bankman-Fried.", "Sam Bankman-Fried", True),
    ("Bankman-Fried", "Sam Bankman-Fried", True),
    ("Sam Altman", "Sam Bankman-Fried", False),
    ("Sam", "Sam Bankman-Fried", False),
    ("Everton", "Everton Football Club", True),
    ("Australia", "Australia's cricket team", True),
    ("Manchester", "Manchester United", False),
    ("Google's", "Google", True),
    ("Insufficient information.", "Insufficient information.", True),
    ("The excerpts do not contain that detail.", "Insufficient information.", True),
    ("No, the article does not mention it.", "no", True),
    ("Google", "Insufficient information.", False),
    ("Insufficient information.", "Yes", False),
    ("", "Yes", False),
    ("It could be Google, Apple, Amazon, Meta, Microsoft, Netflix, Uber, Valve or Tesla honestly", "Google", False),
])
def test_answer_correct(pred, gold, expected):
    assert answer_correct(pred, gold) is expected


def test_abstention_detection():
    assert is_abstention("Insufficient information")
    assert is_abstention("There is not enough information to say.")
    assert not is_abstention("No")


def test_rrf_rewards_agreement():
    assert [i for i, _ in rrf([[1, 2, 3], [3, 2, 4]], k=60)][:2] == [3, 2]


def test_interleave_round_robin_and_document_cap():
    doc = {1: "a", 2: "a", 3: "a", 4: "b", 5: "b", 6: "c"}.get
    assert interleave([[1, 2, 3], [4, 5]], [6], doc, doc_cap=2, size=5) == [1, 4, 2, 5, 6]
    # The cap is relaxed only when nothing else can fill the context.
    assert interleave([[1, 2, 3]], [1, 2, 3], doc, doc_cap=1, size=3) == [1, 2, 3]
    assert interleave([[1, 4], [1, 5]], [], doc, doc_cap=None, size=4) == [1, 5, 4]


def test_source_matcher():
    m = SourceMatcher({"The Independent - Sports", "The Independent - Travel", "Fortune", "TechCrunch"})
    assert m.match("as told by The Independent - Travel") == {"The Independent - Travel"}
    assert m.match("The Independent and TechCrunch reported") == {
        "The Independent - Sports", "The Independent - Travel", "TechCrunch"}
    assert m.match("he made a fortune") == set()


def test_parse_subqueries():
    assert parse_subqueries("1. First one\n- Second\n\nfirst one\n") == ["First one", "Second"]


def test_mcnemar():
    gained, lost, p = mcnemar_exact([False] * 10 + [True] * 5, [True] * 10 + [True] * 5)
    assert (gained, lost) == (10, 0) and p == pytest.approx(2 / 1024)
