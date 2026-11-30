#!/usr/bin/env python3
"""Build report/report.pdf. Every number is read from the files in results/.

    python scripts/07_report.py [--author "Name"]
"""
import argparse
import csv
import statistics
import sys
from collections import Counter
from pathlib import Path
from xml.sax.saxutils import escape

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from reportlab.lib import colors  # noqa: E402
from reportlab.lib.pagesizes import A4  # noqa: E402
from reportlab.lib.styles import ParagraphStyle  # noqa: E402
from reportlab.lib.units import mm  # noqa: E402
from reportlab.pdfbase import pdfmetrics  # noqa: E402
from reportlab.pdfbase.ttfonts import TTFont  # noqa: E402
from reportlab.platypus import (Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table,  # noqa: E402
                                TableStyle)

from mhrag.config import CFG, DATA_PROC, RESULTS, ROOT  # noqa: E402
from mhrag.data import load_corpus  # noqa: E402
from mhrag.evaluate import load_gold  # noqa: E402
from mhrag.failures import evidence_rank  # noqa: E402
from mhrag.io import read_json, read_jsonl  # noqa: E402
from mhrag.retrieval import build_or_load_chunks  # noqa: E402

BLUE, ORANGE = "#2a78d6", "#eb6834"  # validated categorical pair (colour-blind safe)
OUT = ROOT / "report"


# --------------------------------------------------------------------------- data
def table_csv(name: str) -> list[dict]:
    with open(RESULTS / name, encoding="utf-8") as f:
        return list(csv.DictReader(f))


class Data:
    def __init__(self):
        self.split = read_json(DATA_PROC / "split_summary.json")
        self.m = {split: {(r["system"], r["scope"], r["metric"]): float(r["value"])
                          for r in table_csv(f"metrics_{split}.csv")} for split in ("dev", "eval")}
        self.n = {(r["system"], r["scope"], r["metric"]): int(r["n"]) for r in table_csv("metrics_eval.csv")}
        self.cmp = {split: {(r["scope"], r["metric"]): r for r in
                            table_csv(f"comparison_{split}_baseline_vs_improved.csv")}
                    for split in ("dev", "eval")}
        self.abl = {split: {(r["variant"], r["metric"]): float(r["value"])
                            for r in table_csv(f"ablation_{split}.csv") if r["scope"] == "answerable"}
                    for split in ("dev", "eval")}
        self.stats = {f"{s}_{p}": read_json(RESULTS / "failures" / f"failure_stats_{s}_{p}.json")
                      for s in ("baseline", "improved") for p in ("dev", "eval")}
        self.fail = {f"{s}_{p}": table_csv(f"failures/failures_{s}_{p}.csv")
                     for s in ("baseline", "improved") for p in ("dev", "eval")}
        self.oracle = {p: table_csv(f"oracle_diagnostic_{p}.csv") for p in ("dev", "eval")}
        self.per = {f"{s}_{p}": {r["qid"]: r for r in table_csv(f"per_question_{s}_{p}.csv")}
                    for s in ("baseline", "improved") for p in ("dev", "eval")}
        self.runs = {s: read_jsonl(RESULTS / "runs" / f"{s}_eval.jsonl") for s in ("baseline", "improved")}
        self.cases = read_json(RESULTS / "representative_failure_cases.json")
        self.cache = [r["response"] for r in read_jsonl(RESULTS / "llm_cache.jsonl")]
        self.gold = {p: load_gold(p) for p in ("dev", "eval")}
        self.chunks = len(read_jsonl(DATA_PROC / f"chunks_{CFG.chunk_tokens}_{CFG.chunk_overlap_tokens}.jsonl"))

    def oracle_acc(self, split: str, qtype: str) -> tuple[int, int, int]:
        rows = [r for r in self.oracle[split] if r["question_type"] == qtype]
        return (sum(int(r["oracle_correct"]) for r in rows), len(rows),
                sum(int(r["oracle_abstained"]) for r in rows))

    def evidence_depth(self, split: str) -> tuple[int, int]:
        """(evidence sentences retrieved by the improved system, how many of them came from
        the third or a later chunk taken from the same article)."""
        chunks = build_or_load_chunks()
        hits = deep = 0
        for run in read_jsonl(RESULTS / "runs" / f"improved_{split}.jsonl"):
            top = run["ranked"][: CFG.context_k]
            for e in self.gold[split][run["qid"]]["evidence"]:
                rank = evidence_rank(top, e, chunks, CFG.evidence_coverage_threshold)
                if rank:
                    doc_id = chunks[top[rank - 1]]["doc_id"]
                    hits += 1
                    deep += sum(chunks[i]["doc_id"] == doc_id for i in top[:rank]) >= 3
        return hits, deep

    def grounded(self, key: str, qtype: str | None = None) -> tuple[int, int]:
        rows = [r for r in self.per[key].values()
                if r["n_evidence"] != "0" and (qtype is None or r["question_type"] == qtype)]
        k = CFG.context_k
        return sum(r["correct"] == "1" and r[f"complete@{k}"] == "1" for r in rows), len(rows)


# --------------------------------------------------------------------------- figure
def figure(d: Data) -> Path:
    ks = list(CFG.report_ks)
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.35), sharey=True)
    for ax, (metric, title) in zip(axes, (("recall", "Evidence Recall@K"),
                                          ("complete", "Evidence Completeness@K"))):
        for system, color, marker in (("baseline", BLUE, "o"), ("improved", ORANGE, "s")):
            ys = [d.m["eval"][system, "answerable", f"{metric}@{k}"] for k in ks]
            ax.plot(ks, ys, color=color, marker=marker, markersize=5, linewidth=2, label=system.title())
            ax.annotate(f"{ys[-1]:.2f}", (ks[-1], ys[-1]), textcoords="offset points", xytext=(6, -3),
                        fontsize=7.5, color="#0b0b0b")
        ax.set_title(title, fontsize=9)
        ax.set_xticks(ks)
        ax.set_xlim(1.5, 11.2)
        ax.set_ylim(0, 0.8)
        ax.set_xlabel("K (chunks retrieved)", fontsize=8)
        ax.tick_params(labelsize=7.5, length=0)
        ax.grid(axis="y", color="#e5e4e0", linewidth=0.7)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
    axes[0].legend(fontsize=7.5, frameon=False, loc="upper left")
    fig.tight_layout(w_pad=1.5)
    path = OUT / "fig_retrieval_eval.png"
    fig.savefig(path, dpi=220)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- layout
def fonts() -> None:
    base = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    for name, file in (("Body", "DejaVuSerif.ttf"), ("Body-Bold", "DejaVuSerif-Bold.ttf"),
                       ("Body-Italic", "DejaVuSerif-Italic.ttf"),
                       ("Body-BoldItalic", "DejaVuSerif-BoldItalic.ttf"), ("Sans", "DejaVuSans.ttf"),
                       ("Sans-Bold", "DejaVuSans-Bold.ttf"), ("Mono", "DejaVuSansMono.ttf")):
        pdfmetrics.registerFont(TTFont(name, str(base / file)))
    pdfmetrics.registerFontFamily("Body", normal="Body", bold="Body-Bold", italic="Body-Italic",
                                  boldItalic="Body-BoldItalic")
    pdfmetrics.registerFontFamily("Sans", normal="Sans", bold="Sans-Bold", italic="Sans", boldItalic="Sans-Bold")


class Doc:
    def __init__(self):
        fonts()
        body = ParagraphStyle("body", fontName="Body", fontSize=8.6, leading=11.8, spaceAfter=4)
        self.styles = {
            "body": body,
            "title": ParagraphStyle("title", fontName="Sans-Bold", fontSize=14.5, leading=18, spaceAfter=3),
            "sub": ParagraphStyle("sub", parent=body, fontSize=8, textColor=colors.HexColor("#52514e")),
            "h1": ParagraphStyle("h1", fontName="Sans-Bold", fontSize=11, leading=14, spaceBefore=7,
                                 spaceAfter=4, keepWithNext=1),
            "h2": ParagraphStyle("h2", fontName="Sans-Bold", fontSize=9, leading=12, spaceBefore=3,
                                 spaceAfter=2, keepWithNext=1),
            "h2free": ParagraphStyle("h2free", fontName="Sans-Bold", fontSize=9, leading=12, spaceBefore=3,
                                     spaceAfter=2),
            "bullet": ParagraphStyle("bullet", parent=body, leftIndent=10, bulletIndent=1, spaceAfter=1.5),
            "cell": ParagraphStyle("cell", fontName="Sans", fontSize=6.9, leading=8.6),
            "head": ParagraphStyle("head", fontName="Sans-Bold", fontSize=6.9, leading=8.6),
            "caption": ParagraphStyle("caption", parent=body, fontName="Sans", fontSize=7.2, leading=9.4,
                                      textColor=colors.HexColor("#52514e"), spaceBefore=1, spaceAfter=6),
        }
        self.story: list = []
        self.tables = 0

    def p(self, text: str, style: str = "body"):
        self.story.append(Paragraph(text, self.styles[style]))

    def h1(self, text: str):
        self.p(text, "h1")

    def h2(self, text: str, keep: bool = True):
        self.p(text, "h2" if keep else "h2free")

    def bullets(self, items: list[str]):
        for item in items:
            self.story.append(Paragraph(item, self.styles["bullet"], bulletText="•"))
        self.story.append(Spacer(1, 3))

    def table(self, rows: list[list], widths: list[float], caption: str, highlight: tuple[int, ...] = (),
              split: bool = False):
        self.tables += 1
        data = [[Paragraph(str(c), self.styles["head" if i == 0 else "cell"]) for c in row]
                for i, row in enumerate(rows)]
        total = 174 * mm
        t = Table(data, colWidths=[w / sum(widths) * total for w in widths], repeatRows=1)
        style = [
            ("LINEABOVE", (0, 0), (-1, 0), 0.8, colors.black),
            ("LINEBELOW", (0, 0), (-1, 0), 0.5, colors.black),
            ("LINEBELOW", (0, -1), (-1, -1), 0.8, colors.black),
            ("LINEBELOW", (0, 1), (-1, -2), 0.25, colors.HexColor("#d8d7d2")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("TOPPADDING", (0, 0), (-1, -1), 1.6), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.8),
            ("LEFTPADDING", (0, 0), (-1, -1), 2.5), ("RIGHTPADDING", (0, 0), (-1, -1), 2.5),
        ]
        style += [("BACKGROUND", (0, r), (-1, r), colors.HexColor("#eef4fc")) for r in highlight]
        t.setStyle(TableStyle(style))
        cap = Paragraph(f"<b>Table {self.tables}.</b> {caption}", self.styles["caption"])
        if split:  # long tables may break across pages; the header row repeats
            self.story += [t, cap]
        else:
            self.story.append(KeepTogether([t, cap]))

    def build(self, path: Path):
        def footer(canvas, doc):
            canvas.setFont("Sans", 7)
            canvas.setFillColor(colors.HexColor("#52514e"))
            canvas.drawCentredString(A4[0] / 2, 9 * mm, str(doc.page))

        SimpleDocTemplate(str(path), pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm,
                          topMargin=15 * mm, bottomMargin=15 * mm,
                          title="Failure Analysis and Improvement of Multi-hop RAG"
                          ).build(self.story, onFirstPage=footer, onLaterPages=footer)


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def pv(p: str) -> str:
    return "–" if p == "" else ("&lt;0.001" if float(p) < 0.001 else f"{float(p):.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--author", default="")
    args = parser.parse_args()
    from report_text import write  # narrative lives next to this script

    OUT.mkdir(exist_ok=True)
    data = Data()
    doc = Doc()
    write(doc, data, args.author, figure(data))
    doc.build(OUT / "report.pdf")
    print(f"wrote {OUT / 'report.pdf'}")
