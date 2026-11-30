"""Narrative of the report. Numbers come from the ``Data`` object built by 07_report.py.

The interpretation written here refers to the results shipped in results/. If you
change the experiments, re-read the text as well as the regenerated numbers.
"""
import statistics
from collections import Counter
from xml.sax.saxutils import escape

from reportlab.lib.units import mm
from reportlab.platypus import Image

from mhrag.config import CFG
from mhrag.data import load_corpus
from mhrag.improved import SourceMatcher

K = CFG.context_k
TYPES = (("inference_query", "Inference"), ("comparison_query", "Comparison"),
         ("temporal_query", "Temporal"), ("null_query", "Null"))
R_NAMES = {
    "R1_document_crowded_out": "R1 document crowded out",
    "R2_wrong_passage": "R2 wrong passage",
    "R2b_passage_not_candidate": "R2b passage not a candidate",
    "R3_candidate_miss": "R3 candidate miss",
    "G1_false_abstention": "G1 false abstention",
    "G2_wrong_judgement": "G2 wrong yes/no",
    "G3_wrong_answer": "G3 wrong name",
    "G4_missed_abstention": "G4 missed abstention",
}

# Short causes for the case table; the full analysis is in results/representative_failure_cases.md.
SHORT_CAUSE = {
    "q1636": "Whole-question re-ranking scores all chunks of the first article above the second article's passage; all slots go to one document.",
    "q2454": "The question quotes the first article at length; the second passage shares little wording with the question as a whole.",
    "q0033": "The profitability clause matches one earnings article, which takes 7 slots and pushes out the article holding 3 of 4 facts.",
    "q2431": "Crowding hides the Murray passage. The model also abstains with both passages, so there is a second, generation-side weakness.",
    "q2377": "Both articles retrieved, wrong passages: long live-update pages; the $42M sentence does not name the player it concerns.",
    "q1572": "Two clauses are described only abstractly; first-stage retrieval is dominated by the first clause, so their passages never become candidates.",
    "q2278": "A chunk boundary separates the sentence naming Synapse from the fact (“The San Francisco-based company…”). Probe: restoring that text yields the correct answer.",
    "q2290": "Headers drop the publication time needed to order two same-day articles. Probe: restoring it did not stop the refusal, so reasoning also fails.",
    "q0871": "Both facts are present, but the convoluted question states no explicit comparison and the model refuses to draw one.",
    "q1102": "The annotated sentence (how to read a totals bet) does not support what the question attributes to that article.",
}


def f3(x) -> str:
    return f"{float(x):.3f}"


def diff(row) -> str:
    return f"{float(row['difference']):+.3f} [{float(row['ci95_low']):+.3f}, {float(row['ci95_high']):+.3f}]"


def p_value(row) -> str:
    p = row.get("mcnemar_p", "")
    if not p:
        return "–"
    return "&lt;0.001" if float(p) < 0.001 else f"{float(p):.3f}"


def write(doc, d, author: str, fig) -> None:
    ev, dv = d.m["eval"], d.m["dev"]
    cmp_ = d.cmp["eval"]
    bs, be = d.stats["baseline_dev"], d.stats["baseline_eval"]
    is_, ie = d.stats["improved_dev"], d.stats["improved_eval"]
    sp = d.split
    n_eval, n_dev = sp["n_eval"], sp["n_dev"]
    n_ans = d.n["baseline", "answerable", "accuracy"]

    def e(system, scope, metric):
        return ev[system, scope, metric]

    # ------------------------------------------------------------------ title
    doc.p("Failure Analysis and Improvement of Retrieval and Generation in Multi-hop RAG", "title")
    doc.p((f"{escape(author)} · " if author else "") +
          "Stage 3 practical research mini-project · Dataset: MultiHop-RAG (Tang &amp; Yang, COLM 2024)", "sub")
    doc.p(f"<b>Summary.</b> A hybrid-retrieval RAG baseline retrieved all required evidence in its top {K} "
          f"chunks for only {pct(e('baseline', 'answerable', f'complete@{K}'))} of answerable evaluation "
          f"questions. The main cause on the development set was that a cross-encoder scoring each chunk against "
          f"the whole compound question lets one article fill the context. Splitting the question into one "
          f"sub-query per article raised Evidence Completeness@{K} to "
          f"{pct(e('improved', 'answerable', f'complete@{K}'))} and answer accuracy from "
          f"{pct(e('baseline', 'all', 'accuracy'))} to {pct(e('improved', 'all', 'accuracy'))} on {n_eval} "
          f"held-out questions. Most questions still lack at least one required passage.")

    # ------------------------------------------------------------------ 1
    doc.h1("1. Objectives and baseline system")
    doc.p("The goals are to (i) build a standard retrieve–re-rank–generate system, (ii) locate where and why it "
          "fails on questions that need two to four news articles, (iii) design a remedy for one failure type "
          "using development data only, and (iv) measure its effect on separate evaluation data.")
    doc.table([
        ["Component", "Choice and main settings"],
        ["Corpus", f"{sp['n_documents']} news articles; the whole corpus is searched for every question"],
        ["Chunking", f"Whole sentences packed to ≤{CFG.chunk_tokens} tokens, ≤{CFG.chunk_overlap_tokens}-token "
                     f"overlap; each chunk prefixed with title, source and publication date; {d.chunks:,} chunks"],
        ["Sparse retrieval", f"BM25 (rank-bm25 Okapi, lower-cased word tokens, small stop list), top {CFG.bm25_top_n}"],
        ["Dense retrieval", f"BAAI/bge-small-en-v1.5, normalised embeddings, exact cosine search, query "
                            f"instruction prefix, top {CFG.dense_top_n}"],
        ["Fusion", f"Reciprocal rank fusion, k = {CFG.rrf_k}"],
        ["Re-ranking", f"cross-encoder/ms-marco-MiniLM-L6-v2 on the top {CFG.rerank_candidates} fused chunks; "
                       f"top {K} become the context"],
        ["Generation", f"DeepSeek API model <font name='Mono'>{CFG.llm_model}</font>, thinking disabled, "
                       f"temperature 0, ≤{CFG.max_new_tokens} output tokens. Prompt: use only the excerpts; "
                       "answer with a name / Yes / No, or exactly “Insufficient information.”"],
        ["Environment", "Python 3.14, PyTorch 2.15, sentence-transformers 6.3, Apple M4 (MPS), 16 GB"],
    ], [1, 4.6], "Baseline configuration. Both systems share every component in this table.")

    # ------------------------------------------------------------------ 2
    doc.h1("2. Experimental design and metrics")
    doc.h2("2.1 Question selection and Dev / Evaluation separation")
    rows = [["Question type", "In dataset", "Evaluation", "Eval by no. of evidence", "Dev-eligible", "Dev"]]
    for key, name in TYPES:
        t = sp["per_type"][key]
        mix = ", ".join(f"{k}: {v}" for k, v in t["eval_by_evidence_count"].items())
        rows.append([name, t["dataset"], t["eval"], mix, t["dev_eligible"], t["dev"]])
    rows.append(["Total", sp["n_questions_total"], n_eval, "", "", n_dev])
    doc.table(rows, [1.5, 1, 1, 2, 1, 0.6], f"Selection of {n_dev + n_eval} questions (random seed {CFG.seed}).")
    doc.p(f"All four types receive equal weight so that each can be analysed ({CFG.eval_per_type} evaluation and "
          f"{CFG.dev_per_type} development questions per type); within a type, the dataset's mix of evidence "
          f"counts is preserved. The size was kept moderate to limit API cost. The Evaluation set was drawn "
          f"first, as an unbiased sample. Dev questions were then drawn only from questions that share <b>no "
          f"evidence sentence</b> with any evaluation question and are not near-duplicates of one (word-set "
          f"Jaccard &lt; {CFG.near_duplicate_jaccard}). The splits share {sp['shared_evidence_sentences']} "
          f"questions or evidence sentences, but {sp['shared_evidence_docs']} source articles appear in both. "
          f"The filter has a cost: it makes Dev easier than Evaluation (Section 6).")
    doc.p("<b>Leakage control.</b> Retrieval and generation read a file containing only question IDs and "
          "question text (the loader rejects any other field). Answers, evidence and question type are stored "
          "separately and read only by evaluation and analysis. The improvement uses only question text and "
          "corpus metadata. All design choices were made on Dev; settings, prompt and source hashes were "
          "recorded (results/design_freeze.json) before the first Evaluation run.")
    doc.h2("2.2 Metrics")
    doc.bullets([
        "<b>Evidence item:</b> one ground-truth fact sentence, located as a character span in its article. It is "
        f"<i>retrieved at K</i> if the top-K chunks of that article together cover ≥"
        f"{int(100 * CFG.evidence_coverage_threshold)}% of the span.",
        "<b>Evidence Recall@K</b> = mean over answerable questions of (retrieved evidence items ÷ required "
        "items). <b>Evidence Completeness@K</b> = share of answerable questions with every item retrieved. "
        "Null questions have no evidence and are excluded.",
        "<b>Answer accuracy</b> (all questions): text is lower-cased and stripped of punctuation and articles. "
        "Yes/No-type answers match on polarity (yes, true, consistent, agree, similar… versus their opposites). "
        "Names match exactly, when contained in a short answer (≤8 extra words), or as a surname / name without "
        "a generic suffix such as “Football Club”. A null question is correct only if the system abstains.",
        "<b>Insufficient-information handling:</b> null abstention recall (null questions refused), false "
        "abstention rate (answerable questions refused), and the precision and F1 of refusals.",
        f"<b>Grounded accuracy</b> (additional): answerable questions that are correct <i>and</i> have complete "
        f"evidence at K = {K}. <b>Uncertainty:</b> paired bootstrap 95% intervals "
        f"({CFG.bootstrap_samples:,} resamples) and exact McNemar tests on the same questions.",
    ])

    # ------------------------------------------------------------------ 3
    doc.h1("3. Failure analysis of the baseline (Development set)")
    doc.p("A wrong answer is a <b>retrieval failure</b> if any required evidence is missing from the context and "
          "a <b>generation failure</b> if the evidence is complete (or the question is unanswerable). Each missing "
          "sentence is traced through the pipeline; a question takes its most upstream missing stage "
          "(R3 → R2b → R1 → R2).")
    meaning = {
        "R1_document_crowded_out": "Article reached the re-ranker but has no chunk in the context",
        "R2_wrong_passage": "Article is in the context, the needed passage is not",
        "R2b_passage_not_candidate": "Article among candidates, passage not; article absent from context",
        "R3_candidate_miss": "Article never reached the re-ranker",
        "G1_false_abstention": "Refused although evidence was complete",
        "G2_wrong_judgement": "Wrong Yes/No with complete evidence",
        "G3_wrong_answer": "Wrong name with complete evidence",
        "G4_missed_abstention": "Answered an unanswerable question",
    }
    rows = [["Failure type", "Meaning", "Dev questions", "Dev sentences", "Eval base.", "Eval impr."]]
    for key, name in R_NAMES.items():
        sentence = bs["missing_evidence_sentences_by_stage"].get(key, 0) if key.startswith("R") else "–"
        rows.append([name, meaning[key], bs["failure_types"].get(key, 0), sentence,
                     be["failure_types"].get(key, 0), ie["failure_types"].get(key, 0)])
    rows.append(["Correct, evidence incomplete", "Right answer without all required evidence",
                 bs["outcomes"].get("correct_despite_incomplete_retrieval", 0), "–",
                 be["outcomes"].get("correct_despite_incomplete_retrieval", 0),
                 ie["outcomes"].get("correct_despite_incomplete_retrieval", 0)])
    rows.append(["Correct (grounded or null)", "Right answer, nothing missing", bs["outcomes"].get("correct", 0),
                 "–", be["outcomes"].get("correct", 0), ie["outcomes"].get("correct", 0)])
    doc.table(rows, [1.9, 3.6, 0.9, 0.9, 0.7, 0.7],
              f"Outcome of every question. The first column pair is the baseline on Dev ({n_dev} questions); the "
              f"Evaluation columns ({n_eval} questions) were produced after the design was frozen.", highlight=(1,))
    total_missing = sum(bs["missing_evidence_sentences_by_stage"].values())
    cf = bs["subquery_counterfactual"]
    o_inf, o_cmp, o_tmp = (d.oracle_acc("dev", t) for t, _ in TYPES[:3])
    doc.p(f"<b>Retrieval dominates.</b> On Dev, {bs['outcomes']['retrieval_failure']} wrong answers follow "
          f"incomplete retrieval and {bs['outcomes']['generation_failure']} follow complete retrieval; "
          f"{total_missing} of {bs['evidence_sentences_total']} evidence sentences are missing. Four observations "
          f"locate the cause of the largest type, R1:")
    ab = d.abl["dev"]
    doc.bullets([
        f"<b>Crowding.</b> The context holds on average {bs['mean_distinct_docs_in_context']:.2f} distinct "
        f"articles; in {bs['questions_with_one_doc_filling_5_or_more_slots']} of {bs['answerable_questions']} "
        f"answerable questions one article fills at least 5 of the {K} slots.",
        f"<b>The re-ranker loses evidence it was given.</b> The {CFG.rerank_candidates} candidates contain over "
        f"90% of the evidence, yet Recall@{K} is {f3(ab['bm25_only', f'recall@{K}'])} for BM25 alone, "
        f"{f3(ab['hybrid_no_rerank', f'recall@{K}'])} after fusion and only {f3(ab['baseline', f'recall@{K}'])} "
        f"after re-ranking.",
        f"<b>Counterfactual.</b> Of the {cf['R1_sentences']} R1 sentences, {cf['in_top8_under_some_subquery']} "
        f"enter the top {K} (and {cf['in_top3_under_some_subquery']} the top 3) when the same re-ranker is given "
        f"a sub-question about that article instead of the whole question.",
        f"<b>Oracle context (diagnostic only).</b> Given the correct passages, the model answers "
        f"{o_cmp[0]}/{o_cmp[1]} comparison and {o_inf[0]}/{o_inf[1]} inference questions correctly, but only "
        f"{o_tmp[0]}/{o_tmp[1]} temporal ones ({o_tmp[2]} refusals). Comparison and inference errors therefore "
        f"stem from retrieval; temporal questions also have a generation problem.",
    ])
    doc.p("Generation failures are few in the end-to-end baseline mainly because incomplete retrieval comes "
          "first. All of the baseline's wrong answers on incomplete Dev contexts were refusals rather than "
          "invented answers, and every Dev and Evaluation null question was refused (no G4 cases).")

    # Case table ---------------------------------------------------------
    doc.h2("3.1 Ten representative cases (baseline, Dev)", keep=False)
    rows = [["# / ID", "Question (verbatim) and ground truth", "Retrieved top 8 → generated answer",
             "Type and underlying cause"]]
    for n, c in enumerate(d.cases, 1):
        comp = Counter((x["source"], x["title"]) for x in c["context"])
        retrieved = "; ".join(
            f"{v}× {escape(src)}, “{escape(title if len(title) <= 34 else title[:33].rstrip() + '…')}”"
            for (src, title), v in comp.most_common())
        ranks = []
        for i, item in enumerate(c["evidence"], 1):
            if item["in_context"]:
                ranks.append(f"E{i} ✓ rank {item['rank_final']}")
            else:
                final = item["rank_final"] or "none"
                sub = item.get("rank_under_subquery") or "none"
                ranks.append(f"E{i} ✗ (re-rank {final}; sub-query {sub})")
        ftype = R_NAMES.get(c["failure_type"], c["failure_type"])
        oracle = c.get("oracle_prediction") or "n/a"
        rows.append([
            f"{n}<br/>{c['qid']}",
            f"{escape(c['question'])}<br/><b>Truth:</b> {escape(c['gold_answer'])}",
            f"{retrieved}<br/>{'<br/>'.join(ranks)}<br/><b>Answer:</b> {escape(c['prediction'])}"
            f"<br/><i>With oracle passages:</i> {escape(oracle)}",
            f"<b>{ftype}.</b> {SHORT_CAUSE[c['qid']]}",
        ])
    doc.table(rows, [0.55, 3.2, 2.15, 2.1],
              "E<i>n</i> = required evidence sentence <i>n</i>; “re-rank” and “sub-query” are its rank under "
              "whole-question and sub-question re-ranking (“none” = not among the candidates). Evidence text, "
              "retrieved chunk text, all stage ranks and longer analyses: results/representative_failure_cases.*",
              split=True)

    c1 = d.cases[0]
    doc.p(f"<b>Case 1 in detail.</b> BM25 ranks the missed Yardbarker sentence "
          f"{c1['evidence'][1]['rank_bm25']} and fusion ranks it {c1['evidence'][1]['rank_fused']}, so indexing "
          f"and first-stage search worked. The cross-encoder is pointwise: each chunk is scored against both "
          f"clauses at once, with no notion of what is already covered. Chunks about the first clause match many "
          f"question words and take every slot; the second passage drops to rank "
          f"{c1['evidence'][1]['rank_final']}. Re-scored against its own sub-question it ranks "
          f"{c1['evidence'][1]['rank_under_subquery']}. Cases 2–4 share this mechanism; cases 5–10 show that "
          f"passage selection, chunking, metadata handling, generation and annotation errors also matter.")

    # ------------------------------------------------------------------ 4
    doc.h1("4. Improvement: sub-query retrieval and re-ranking")
    doc.p(f"<b>Why this failure.</b> R1 is the largest failure type ({bs['failure_types']['R1_document_crowded_out']} "
          f"of {bs['outcomes']['retrieval_failure'] + bs['outcomes']['generation_failure']} Dev errors), the "
          f"evidence is already within reach of the pipeline, and the counterfactual gives a specific mechanism "
          f"to act on. <b>Rationale.</b> If the re-ranker fails because the query mixes several information needs, "
          f"each need should be searched and scored separately, and each should be guaranteed context slots.")
    doc.p(f"<b>Implementation.</b> (1) The LLM receives only the question, with two invented examples, and writes "
          f"at most 4 self-contained search queries, one per article or claim. (2) Each sub-query runs through the "
          f"unchanged hybrid search and cross-encoder ({CFG.rerank_candidates} candidates), scored against the "
          f"<i>sub-query</i>. (3) The context is filled round-robin from the sub-query rankings, skipping "
          f"duplicates; the whole-question ranking is a fallback. Chunks, models, context size and answer prompt "
          f"are unchanged. <b>Expected effects:</b> higher recall and especially completeness; fewer false "
          f"refusals; extra latency and one extra LLM call per question; a risk that richer context makes the "
          f"model answer unanswerable questions.")
    doc.p("Two additional ideas, a per-article chunk cap (to force diversity) and a filter restricting a "
          "sub-query to the news source it names, were tested as well. Selection rule: highest Dev "
          "Completeness@8, then Recall@8, then the simpler variant.")
    variants = [
        ("bm25_only", "BM25 only"), ("dense_only", "Dense only"), ("hybrid_no_rerank", "Hybrid, no re-ranker"),
        ("baseline", "Baseline (hybrid + re-ranker)"), ("doc_cap_1", "Baseline + cap 1 per article"),
        ("doc_cap_2", "Baseline + cap 2"), ("source_quota_cap_2", "Quota per named source + cap 2 (no LLM)"),
        ("decompose_no_rerank", "Sub-queries, no re-ranker"), ("decompose", "<b>Sub-queries (selected)</b>"),
        ("decompose_source", "Sub-queries + source filter"), ("decompose_cap_2", "Sub-queries + cap 2"),
        ("decompose_source_cap_2", "Sub-queries + filter + cap 2"),
    ]
    rows = [["Variant", f"Dev R@{K}", f"Dev C@{K}", "Dev R@4", f"Eval R@{K}*", f"Eval C@{K}*"]]
    for key, name in variants:
        rows.append([name, f3(d.abl["dev"][key, f"recall@{K}"]), f3(d.abl["dev"][key, f"complete@{K}"]),
                     f3(d.abl["dev"][key, "recall@4"]), f3(d.abl["eval"][key, f"recall@{K}"]),
                     f3(d.abl["eval"][key, f"complete@{K}"])])
    doc.table(rows, [3.2, 1, 1, 1, 1, 1],
              "Retrieval ablation (R = recall, C = completeness). *Evaluation columns were computed after the "
              "freeze as a secondary analysis and did not influence the choice.",
              highlight=([v[0] for v in variants].index("decompose") + 1,))
    ae = d.abl["eval"]
    hits, deep = d.evidence_depth("dev")
    doc.p(f"The first hypothesis, a per-article cap, was rejected: it raises baseline completeness slightly but "
          f"lowers baseline Recall@{K}, and it <i>hurts</i> sub-query retrieval. In the selected system {deep} of "
          f"{hits} retrieved Dev evidence sentences sit in the third or a later chunk taken from their article, "
          f"which a cap of two would remove. With sub-queries the re-ranker becomes useful again "
          f"(Dev Recall@{K} {f3(ab['decompose_no_rerank', f'recall@{K}'])} without it, "
          f"{f3(ab['decompose', f'recall@{K}'])} with it), which supports the diagnosis that the compound query, "
          f"not the model itself, was the main problem. The source filter tied on Dev and was dropped for "
          f"simplicity; on Evaluation it would have scored {f3(ae['decompose_source', f'recall@{K}'])} versus "
          f"{f3(ae['decompose', f'recall@{K}'])} Recall@{K}. The choice was not changed after seeing this.")

    # ------------------------------------------------------------------ 5
    doc.h1("5. Results on the Evaluation set")
    rows = [["Metric", "Scope (n)", "Baseline", "Improved", "Difference [95% CI]", "McNemar p"]]
    spec = [("answerable", f"recall@{k}", f"Evidence Recall@{k}") for k in (2, 4, K, 10)]
    spec += [("answerable", f"complete@{k}", f"Evidence Completeness@{k}") for k in (2, 4, K, 10)]
    spec += [("all", "accuracy", "Answer accuracy"), ("answerable", "accuracy", "Answer accuracy"),
             ("unanswerable", "null_abstention_recall", "Null abstention recall"),
             ("answerable", "false_abstention_rate", "False abstention rate")]
    for scope, metric, name in spec:
        r = cmp_[scope, metric]
        rows.append([name, f"{scope} ({r['n']})", f3(r["baseline"]), f3(r["improved"]), diff(r), p_value(r)])
    for metric, name in (("abstention_precision", "Abstention precision"), ("abstention_f1", "Abstention F1")):
        rows.append([name, f"all ({n_eval})", f3(e("baseline", "all", metric)), f3(e("improved", "all", metric)),
                     f"{e('improved', 'all', metric) - e('baseline', 'all', metric):+.3f}", "–"])
    gb, gi = d.grounded("baseline_eval"), d.grounded("improved_eval")
    rows.append(["Grounded accuracy", f"answerable ({gb[1]})", f3(gb[0] / gb[1]), f3(gi[0] / gi[1]),
                 f"{(gi[0] - gb[0]) / gb[1]:+.3f}", "–"])
    doc.table(rows, [2.2, 1.5, 0.8, 0.8, 1.8, 0.8],
              "Main comparison, identical questions, chunks, models and context size.",
              highlight=(spec.index(("answerable", f"complete@{K}", f"Evidence Completeness@{K}")) + 1,
                         spec.index(("all", "accuracy", "Answer accuracy")) + 1))
    doc.story.append(Image(str(fig), width=165 * mm, height=165 * mm * 2.35 / 7.0))
    doc.p("<b>Figure 1.</b> Retrieval on answerable Evaluation questions (same scale in both panels).", "caption")

    rows = [["Type", f"R@{K} base → impr.", f"C@{K} base → impr.", "Accuracy base → impr.",
             "Grounded (impr.)", "Oracle accuracy"]]
    for key, name in TYPES:
        acc = f"{f3(e('baseline', key, 'accuracy'))} → {f3(e('improved', key, 'accuracy'))}"
        if key == "null_query":
            rows.append([name, "–", "–", acc, "–", "–"])
            continue
        g, o = d.grounded("improved_eval", key), d.oracle_acc("eval", key)
        rows.append([name,
                     f"{f3(e('baseline', key, f'recall@{K}'))} → {f3(e('improved', key, f'recall@{K}'))}",
                     f"{f3(e('baseline', key, f'complete@{K}'))} → {f3(e('improved', key, f'complete@{K}'))}",
                     acc, f"{g[0]}/{g[1]}", f"{o[0]}/{o[1]} ({o[2]} refused)"])
    doc.table(rows, [1.2, 1.7, 1.7, 1.7, 1.1, 1.5], "Results by question type (Evaluation).")

    acc = cmp_["all", "accuracy"]
    doc.h2("5.1 Interpretation")
    doc.p(f"<b>Retrieval.</b> Completeness@{K} rose by "
          f"{100 * float(cmp_['answerable', f'complete@{K}']['difference']):.1f} points, and article-level "
          f"recall from {f3(e('baseline', 'answerable', f'doc_recall@{K}'))} to "
          f"{f3(e('improved', 'answerable', f'doc_recall@{K}'))}. The context became more diverse "
          f"({be['mean_distinct_docs_in_context']:.2f} → {ie['mean_distinct_docs_in_context']:.2f} articles; "
          f"crowded questions {be['questions_with_one_doc_filling_5_or_more_slots']} → "
          f"{ie['questions_with_one_doc_filling_5_or_more_slots']}). Missing R1 sentences fell from "
          f"{be['missing_evidence_sentences_by_stage']['R1_document_crowded_out']} to "
          f"{ie['missing_evidence_sentences_by_stage']['R1_document_crowded_out']}, and first-stage misses (R3) "
          f"from {be['missing_evidence_sentences_by_stage']['R3_candidate_miss']} to "
          f"{ie['missing_evidence_sentences_by_stage']['R3_candidate_miss']}, as focused queries search separately "
          f"and the candidate pool is larger ({statistics.mean(len(r['candidates']) for r in d.runs['improved']):.0f} "
          f"chunks on average versus {CFG.rerank_candidates}). Requiring 100% instead of 50% span coverage gives "
          f"Recall@{K} of {f3(e('baseline', 'answerable', f'recall_strict@{K}'))} / "
          f"{f3(e('improved', 'answerable', f'recall_strict@{K}'))}, so the threshold does not drive the result.")
    complete = (d.n["improved", "complete_retrieval", "accuracy"], d.n["improved", "incomplete_retrieval", "accuracy"])
    lost = [q for q, r in d.per["baseline_eval"].items()
            if r["correct"] == "1" and d.per["improved_eval"][q]["correct"] == "0"]
    lost_types = Counter(d.per["baseline_eval"][q]["question_type"].split("_")[0] for q in lost)
    doc.p(f"<b>Generation.</b> {acc['gained']} questions were gained and {acc['lost']} lost "
          f"({', '.join(f'{v} {k}' for k, v in lost_types.items())}). The gain comes mainly from fewer false "
          f"refusals. With complete evidence the improved system is {pct(e('improved', 'complete_retrieval', 'accuracy'))} "
          f"accurate (n = {complete[0]}); without it, {pct(e('improved', 'incomplete_retrieval', 'accuracy'))} "
          f"(n = {complete[1]}). All {CFG.eval_per_type} null questions were still refused, so the extra context "
          f"did not induce answers to unanswerable questions.")
    # Yes/no answered on incomplete evidence.
    rows_i = d.per["improved_eval"].values()
    yn = [r for r in rows_i if r["gold_answer"].lower() in ("yes", "no") and r[f"complete@{K}"] == "0"
          and r["abstained"] == "0"]
    yn_ok = sum(r["correct"] == "1" for r in yn)
    inf_ans = Counter(g["answer"] for g in d.gold["eval"].values() if g["question_type"] == "inference_query")
    top2 = inf_ans.most_common(2)
    doc.p(f"<b>Accuracy overstates grounded reasoning.</b> {ie['outcomes']['correct_despite_incomplete_retrieval']} "
          f"improved answers are correct although evidence is missing. Of {len(yn)} Yes/No questions answered on "
          f"incomplete evidence, {yn_ok} were right: a coin flip gets half, and the question itself states the "
          f"claims to be checked, which may let one article be enough. Inference answers are concentrated "
          f"({top2[0][0]} and {top2[1][0]} are the answer to {top2[0][1] + top2[1][1]} of "
          f"{CFG.eval_per_type}), so partial evidence or the model's prior knowledge may suffice. Grounded "
          f"accuracy ({pct(gb[0] / gb[1])} → {pct(gi[0] / gi[1])}) is the more conservative measure.")
    o_t = d.oracle_acc("eval", "temporal_query")
    doc.p(f"<b>Temporal questions</b> remain hardest (Completeness@{K} "
          f"{f3(e('improved', 'temporal_query', f'complete@{K}'))}). With oracle passages the model refuses "
          f"{o_t[2]} of {o_t[1]}. The improved system scores above this “oracle” on temporal accuracy, so the "
          f"oracle is a diagnostic and not an upper bound: with {K} chunks the model apparently commits to Yes/No "
          f"more readily than with only two or three passages, sometimes without the decisive fact.")

    # Cost ----------------------------------------------------------------
    secs = {s: [r["retrieval_seconds"] for r in d.runs[s]] for s in d.runs}
    tokens = {k: sum(c[k] for c in d.cache) for k in ("prompt_tokens", "cached_prompt_tokens", "output_tokens")}
    usd = ((tokens["prompt_tokens"] - tokens["cached_prompt_tokens"]) * CFG.price_input_miss
           + tokens["cached_prompt_tokens"] * CFG.price_input_hit
           + tokens["output_tokens"] * CFG.price_output) / 1e6
    n_sub = statistics.mean(len(r["subqueries"]) for r in d.runs["improved"])
    doc.p(f"<b>Cost.</b> Mean retrieval time per question rose from {statistics.mean(secs['baseline']):.2f} s to "
          f"{statistics.mean(secs['improved']):.2f} s (medians {statistics.median(secs['baseline']):.2f} / "
          f"{statistics.median(secs['improved']):.2f} s), including the decomposition call; the improved system "
          f"averages {n_sub:.1f} sub-queries and correspondingly more cross-encoder work. All {len(d.cache):,} "
          f"API requests in this study used {tokens['prompt_tokens'] / 1e6:.2f} M input and "
          f"{tokens['output_tokens'] / 1e3:.1f} k output tokens, about ${usd:.2f} at off-peak list prices.")

    # ------------------------------------------------------------------ 6
    doc.h1("6. Limitations and conclusions")
    miss_i = ie["missing_evidence_sentences_by_stage"]
    sources = SourceMatcher({x["source"] for x in load_corpus()})
    nulls = [g for g in d.gold["eval"].values() if g["question_type"] == "null_query"]
    absent = sum(not sources.match(g["query"]) for g in nulls)
    doc.bullets([
        f"<b>The problem is reduced, not solved.</b> {pct(1 - e('improved', 'answerable', f'complete@{K}'))} of "
        f"answerable questions still lack evidence. The largest remaining gap is now the wrong passage from the "
        f"right article ({miss_i['R2_wrong_passage']} of {sum(miss_i.values())} missing sentences), then "
        f"{miss_i['R1_document_crowded_out']} R1. Questions with 3–4 evidence items compete for {K} slots.",
        f"<b>Decomposition dependence.</b> Quality rests on an LLM rewrite that was not separately evaluated; a "
        f"vague or merged sub-query reproduces the original failure. Latency and calls increase.",
        f"<b>Dev is not representative.</b> Excluding facts shared with Evaluation removed many popular-topic "
        f"questions (only {sp['per_type']['inference_query']['dev_eligible']} of "
        f"{sp['per_type']['inference_query']['remaining']} remaining inference questions were eligible) and "
        f"left more two-evidence questions. Dev Completeness@{K} ({f3(dv['improved', 'answerable', f'complete@{K}'])}) "
        f"is far above Evaluation ({f3(e('improved', 'answerable', f'complete@{K}'))}); failure shares estimated "
        f"on Dev also under-state first-stage misses.",
        f"<b>Easy refusals.</b> {absent} of {len(nulls)} evaluation null questions cite no outlet present in the "
        f"corpus, and the baseline already refuses 100%. The study cannot show how either system handles harder "
        f"unanswerable questions. The strict refusal instruction may also contribute to the false refusals on "
        f"temporal questions; no alternative prompt was tested.",
        "<b>Measurement.</b> One answer model, one run and 60 questions per type give wide per-type intervals. "
        "Matching is rule-based (a manual look at wrong non-refusals found one ambiguous temporal item counted "
        "as wrong). Some evidence annotations do not support their question (case 10). The hosted model may "
        "change; cached responses make the reported run repeatable, not the model itself.",
        "<b>Untouched causes.</b> Chunk-boundary coreference (case 7, confirmed by a probe) and refusals on "
        "temporal comparisons (cases 4, 8, 9) suggest entity-aware chunking and a prompt that permits inference "
        "across excerpts. Full timestamps in chunk headers are needed for case 8 but did not suffice alone. These "
        "and the source filter should be tested on a new Dev sample, followed by a fresh evaluation sample.",
    ])
    doc.p(f"<b>Conclusion.</b> The baseline's main weakness was not finding candidates but choosing among them: "
          f"re-ranking a compound question favoured one article. Retrieving and re-ranking per sub-question "
          f"addresses that mechanism with unchanged models and context size, and on held-out questions improved "
          f"Evidence Recall@{K} from {f3(e('baseline', 'answerable', f'recall@{K}'))} to "
          f"{f3(e('improved', 'answerable', f'recall@{K}'))}, Completeness@{K} from "
          f"{f3(e('baseline', 'answerable', f'complete@{K}'))} to "
          f"{f3(e('improved', 'answerable', f'complete@{K}'))} and accuracy from "
          f"{f3(e('baseline', 'all', 'accuracy'))} to {f3(e('improved', 'all', 'accuracy'))}. The gain in "
          f"grounded accuracy is real but leaves most answerable questions without a fully supported correct "
          f"answer.")
    doc.p("<b>References.</b> Tang, Y. &amp; Yang, Y. <i>MultiHop-RAG: Benchmarking Retrieval-Augmented "
          "Generation for Multi-Hop Queries</i>, arXiv:2401.15391 (COLM 2024). Robertson &amp; Zaragoza, "
          "<i>The Probabilistic Relevance Framework: BM25 and Beyond</i>, 2009. Cormack et al., <i>Reciprocal "
          "Rank Fusion</i>, SIGIR 2009. Xiao et al., <i>C-Pack (BGE embeddings)</i>, 2023. Nogueira &amp; Cho, "
          "<i>Passage Re-ranking with BERT</i>, 2019.")


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"
