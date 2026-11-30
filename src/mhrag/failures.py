"""Automatic failure diagnosis from a finished run and the ground truth.

Retrieval failure types (answerable questions whose evidence is incomplete in the
generator's context). Each missing evidence sentence is assigned one stage:

R1 document_crowded_out   its document reached the re-ranker's candidates but no chunk
                          of that document made the final context
R2 wrong_passage          its document is in the context, but not the needed passage
R3 candidate_miss         its document never reached the re-ranker's candidates
R2b passage_not_candidate the document reached the candidates, the needed passage did
                          not, and the document is absent from the context

A question takes the most upstream stage among its missing sentences
(R3 > R2b > R1 > R2).

Generation failure types (wrong answer although the context was complete, or an
unanswerable question):

G1 false_abstention       says "insufficient information" although evidence is present
G2 wrong_judgement        wrong Yes/No (or equivalent) decision
G3 wrong_answer           wrong name or phrase
G4 missed_abstention      answers an unanswerable question
"""
from __future__ import annotations

from collections import Counter

from .config import CFG, Config
from .metrics import covered_fraction, normalize, polarity

R_ORDER = ["R3_candidate_miss", "R2b_passage_not_candidate", "R1_document_crowded_out", "R2_wrong_passage"]


def evidence_rank(ids: list[int], evidence: dict, chunks: list[dict], threshold: float) -> int | None:
    """1-based rank of the first chunk that alone covers the evidence sentence."""
    for rank, i in enumerate(ids, start=1):
        if chunks[i]["doc_id"] == evidence["doc_id"] and \
                covered_fraction(evidence, [chunks[i]]) >= threshold - 1e-9:
            return rank
    return None


def diagnose_evidence(run: dict, gold: dict, chunks: list[dict], cfg: Config = CFG) -> list[dict]:
    context = run["ranked"][: cfg.context_k]
    context_chunks = [chunks[i] for i in context]
    context_docs = {c["doc_id"] for c in context_chunks}
    candidate_docs = {chunks[i]["doc_id"] for i in run["candidates"]}
    out = []
    for e in gold["evidence"]:
        threshold = cfg.evidence_coverage_threshold
        hit = covered_fraction(e, context_chunks) >= threshold - 1e-9
        item = {
            "source": e["source"], "published": e["published_at"][:10], "title": e["title"],
            "doc_id": e["doc_id"], "fact": e["fact"], "in_context": hit,
            "rank_bm25": evidence_rank(run.get("bm25", []), e, chunks, threshold),
            "rank_dense": evidence_rank(run.get("dense", []), e, chunks, threshold),
            "rank_fused": evidence_rank(run.get("fused", []), e, chunks, threshold),
            "rank_final": evidence_rank(run["ranked"], e, chunks, threshold),
        }
        if not hit:
            if e["doc_id"] in context_docs:
                stage = "R2_wrong_passage"
            elif e["doc_id"] not in candidate_docs:
                stage = "R3_candidate_miss"
            elif evidence_rank(run["candidates"], e, chunks, threshold) is None:
                stage = "R2b_passage_not_candidate"
            else:
                stage = "R1_document_crowded_out"
            item["missing_stage"] = stage
        out.append(item)
    return out


def generation_type(gold: dict, scored: dict) -> str:
    if not gold["evidence"]:
        return "G4_missed_abstention"
    if scored["abstained"]:
        return "G1_false_abstention"
    words = normalize(gold["answer"]).split()
    if len(words) == 1 and polarity(words[0]):
        return "G2_wrong_judgement"
    return "G3_wrong_answer"


def diagnose(run: dict, gold: dict, scored: dict, chunks: list[dict], cfg: Config = CFG) -> dict:
    context = [chunks[i] for i in run["ranked"][: cfg.context_k]]
    per_doc = Counter(c["doc_id"] for c in context)
    evidence = diagnose_evidence(run, gold, chunks, cfg)
    missing = [e["missing_stage"] for e in evidence if not e["in_context"]]
    complete = bool(evidence) and not missing
    correct = bool(scored["correct"])
    if not gold["evidence"]:
        category = "correct" if correct else "generation_failure"
        failure = "" if correct else "G4_missed_abstention"
    elif correct:
        category = "correct" if complete else "correct_despite_incomplete_retrieval"
        failure = ""
    elif not complete:
        category = "retrieval_failure"
        failure = min(missing, key=R_ORDER.index)
    else:
        category = "generation_failure"
        failure = generation_type(gold, scored)
    return {
        "qid": run["qid"], "system": run["system"], "question_type": gold["question_type"],
        "question": gold["query"], "gold_answer": gold["answer"], "prediction": run["answer"],
        "correct": int(correct), "outcome": category, "failure_type": failure,
        "n_evidence": len(evidence), "n_evidence_missing": len(missing),
        "retrieval_incomplete": int(bool(missing)),
        "distinct_docs_in_context": len(per_doc),
        "max_chunks_from_one_doc": max(per_doc.values()),
        "evidence": evidence,
        "context": [
            {"rank": n, "chunk_id": c["chunk_id"], "doc_id": c["doc_id"], "source": c["source"],
             "published": c["published_at"][:10], "title": c["title"],
             "score": run["scores"][n - 1] if "scores" in run else None, "text": c["body"]}
            for n, c in enumerate(context, start=1)
        ],
    }
