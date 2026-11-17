#!/usr/bin/env python3
"""Render `reports/paper.md` to an A4 PDF.

A deliberately small markdown subset is supported, because the report is
authored in the repo and must stay diff-able:

    # / ## / ### headings
    paragraphs, **bold**, `code`, *italic*
    - bullet lists
    | pipe | tables | (second row is the --- separator)
    ![caption](relative/path.png)     centred figure + caption
    ``` fenced code blocks ```        monospace block

Usage:
    python tools/build_paper_pdf.py
    python tools/build_paper_pdf.py --source reports/paper.md --output out.pdf
"""
from __future__ import annotations

import argparse
import os
import re
import sys

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.lib.utils import ImageReader
from reportlab.platypus import (BaseDocTemplate, Frame, Image, KeepTogether,
                                PageTemplate, Paragraph, Spacer, Table,
                                TableStyle)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAGE_W, PAGE_H = A4
MARGIN_X, MARGIN_TOP, MARGIN_BOTTOM = 18 * mm, 16 * mm, 16 * mm
FRAME_W = PAGE_W - 2 * MARGIN_X

ACCENT = colors.HexColor("#17365d")
RULE = colors.HexColor("#dbe3ed")
MUTED = colors.HexColor("#526579")


def styles():
    base = getSampleStyleSheet()
    s = {}
    s["title"] = ParagraphStyle(
        "title", parent=base["Title"], fontName="Helvetica-Bold",
        fontSize=19, leading=23, textColor=ACCENT, alignment=TA_LEFT,
        spaceAfter=4)
    s["meta"] = ParagraphStyle(
        "meta", parent=base["Normal"], fontName="Helvetica", fontSize=9.5,
        leading=13, textColor=MUTED, spaceAfter=2)
    s["h2"] = ParagraphStyle(
        "h2", parent=base["Heading2"], fontName="Helvetica-Bold", fontSize=12,
        leading=15, textColor=ACCENT, spaceBefore=13, spaceAfter=5)
    s["h3"] = ParagraphStyle(
        "h3", parent=base["Heading3"], fontName="Helvetica-Bold", fontSize=10.2,
        leading=13, textColor=colors.HexColor("#2d3748"),
        spaceBefore=9, spaceAfter=3)
    s["body"] = ParagraphStyle(
        "body", parent=base["Normal"], fontName="Helvetica", fontSize=9.3,
        leading=13.2, alignment=TA_JUSTIFY, spaceAfter=5.5)
    s["bullet"] = ParagraphStyle(
        "bullet", parent=s["body"], leftIndent=12, bulletIndent=3,
        spaceAfter=2.5)
    s["caption"] = ParagraphStyle(
        "caption", parent=base["Normal"], fontName="Helvetica-Oblique",
        fontSize=8, leading=10.5, textColor=MUTED, alignment=TA_CENTER,
        spaceBefore=2, spaceAfter=9)
    s["cell"] = ParagraphStyle(
        "cell", parent=base["Normal"], fontName="Helvetica", fontSize=7.9,
        leading=9.8)
    s["cellhead"] = ParagraphStyle(
        "cellhead", parent=s["cell"], fontName="Helvetica-Bold",
        textColor=colors.HexColor("#24527a"))
    s["code"] = ParagraphStyle(
        "code", parent=base["Normal"], fontName="Courier", fontSize=7.4,
        leading=9.6, textColor=colors.HexColor("#243b53"),
        leftIndent=6, backColor=colors.HexColor("#f7f9fc"),
        borderPadding=5, spaceBefore=3, spaceAfter=8)
    return s


def inline(text: str) -> str:
    text = (text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"`(.+?)`", r'<font name="Courier" size="8.2">\1</font>', text)
    text = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"<i>\1</i>", text)
    return text


def wlen(text: str) -> float:
    """Rendered width proxy: monospace runs are ~35% wider than body text."""
    total = 0.0
    for part in re.split(r"(`[^`]*`)", text.replace("**", "")):
        if part.startswith("`") and part.endswith("`"):
            total += len(part) * 1.4
        else:
            total += len(part)
    return total


def make_table(rows, st):
    header, body = rows[0], rows[1:]
    ncol = len(header)
    lens = [max([wlen(header[i])] + [wlen(r[i]) for r in body if i < len(r)])
            for i in range(ncol)]

    # choose the largest font whose header widths still fit the frame, then
    # hand any leftover space to the columns with long body text
    chosen = None
    for fs in (7.9, 7.6, 7.3, 7.0, 6.6, 6.3):
        cell = ParagraphStyle(f"c{fs}", parent=st["cell"],
                              fontSize=fs, leading=fs * 1.28)
        head = ParagraphStyle(f"h{fs}", parent=st["cellhead"],
                              fontSize=fs, leading=fs * 1.28)
        char_w = fs * 0.176 * mm
        # +20pt accounts for the 3.5mm+3.5mm cell padding used below
        min_w = [(len(header[i]) * char_w * 1.14) + 20 for i in range(ncol)]
        chosen = (cell, head, min_w)
        if sum(min_w) <= FRAME_W - 2:
            break
    cell, head, min_w = chosen
    slack = max(0.0, FRAME_W - sum(min_w))
    bonus = [max(lens[i] - len(header[i]), 0) for i in range(ncol)]
    bsum = sum(bonus)
    widths = [min_w[i] + (slack * bonus[i] / bsum if bsum else slack / ncol)
              for i in range(ncol)]
    total = sum(widths)
    if total > FRAME_W:                           # last resort
        widths = [w * FRAME_W / total for w in widths]

    data = [[Paragraph(inline(c), head) for c in header]]
    for r in body:
        data.append([Paragraph(inline(c), cell) for c in r])

    table = Table(data, colWidths=widths, repeatRows=1, hAlign="LEFT")

    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eef3f9")),
        ("LINEBELOW", (0, 0), (-1, 0), 0.7, colors.HexColor("#cfdae7")),
        ("LINEBELOW", (0, 1), (-1, -1), 0.25, colors.HexColor("#edf1f6")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 3.5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 3.5),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    return table


def figure(path: str, caption: str, st):
    full = path if os.path.isabs(path) else os.path.join(ROOT, path)
    if not os.path.exists(full):
        print(f"[warn] missing figure: {path}", file=sys.stderr)
        return []
    iw, ih = ImageReader(full).getSize()
    width = min(FRAME_W * 0.94, FRAME_W)
    height = width * ih / iw
    max_h = 88 * mm
    if height > max_h:
        height = max_h
        width = height * iw / ih
    return [KeepTogether([Image(full, width=width, height=height,
                                hAlign="CENTER"),
                          Paragraph(inline(caption), st["caption"])])]


def parse(md: str, st):
    flow = []
    lines = md.splitlines()
    i = 0
    first_h1 = True
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        if not stripped:
            i += 1
            continue

        if stripped.startswith("```"):
            i += 1
            block = []
            while i < len(lines) and not lines[i].strip().startswith("```"):
                block.append(lines[i].replace("&", "&amp;")
                             .replace("<", "&lt;").replace(">", "&gt;"))
                i += 1
            i += 1
            flow.append(Paragraph("<br/>".join(block) or "&nbsp;", st["code"]))
            continue

        if stripped.startswith("!["):
            m = re.match(r"!\[(.*?)\]\((.*?)\)", stripped)
            if m:
                flow += figure(m.group(2), m.group(1), st)
            i += 1
            continue

        if stripped.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r":?-{2,}:?", c) for c in cells if c):
                    rows.append(cells)
                i += 1
            if rows:
                flow.append(Spacer(1, 3))
                table = make_table(rows, st)
                # keep small tables on one page; long ones may break, with the
                # header row repeated (repeatRows=1)
                flow.append(KeepTogether([table]) if len(rows) <= 8 else table)
                flow.append(Spacer(1, 7))
            continue

        if stripped.startswith("### "):
            flow.append(Paragraph(inline(stripped[4:]), st["h3"]))
            i += 1
            continue

        if stripped.startswith("## "):
            flow.append(Paragraph(inline(stripped[3:]), st["h2"]))
            i += 1
            continue

        if stripped.startswith("# "):
            style = st["title"] if first_h1 else st["h2"]
            flow.append(Paragraph(inline(stripped[2:]), style))
            first_h1 = False
            i += 1
            continue

        if stripped.startswith("- "):
            while i < len(lines) and lines[i].strip().startswith("- "):
                flow.append(Paragraph(inline(lines[i].strip()[2:]),
                                      st["bullet"], bulletText="•"))
                i += 1
            continue

        if re.match(r"^\d+\.\s", stripped):
            while i < len(lines) and re.match(r"^\d+\.\s", lines[i].strip()):
                flow.append(Paragraph(inline(lines[i].strip()),
                                      st["bullet"]))
                i += 1
            continue

        # paragraph: join until blank line or a structural line
        buf = [stripped]
        i += 1
        while i < len(lines):
            nxt = lines[i].strip()
            if (not nxt or nxt.startswith(("#", "|", "```", "![", "- "))
                    or re.match(r"^\d+\.\s", nxt)):
                break
            buf.append(nxt)
            i += 1
        text = " ".join(buf)
        style = st["meta"] if text.startswith("ELEC3544") or "Group 27" in text[:40] else st["body"]
        flow.append(Paragraph(inline(text), style))
    return flow


def build(source: str, output: str) -> None:
    st = styles()
    md = open(source, encoding="utf-8").read()
    doc = BaseDocTemplate(
        output, pagesize=A4,
        leftMargin=MARGIN_X, rightMargin=MARGIN_X,
        topMargin=MARGIN_TOP, bottomMargin=MARGIN_BOTTOM,
        title="Predicting Agentic Output Token Length Before Execution",
        author="Group 27: YUAN XUSHI, Tam Kin Ming")

    def footer(canvas, _doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 7.5)
        canvas.setFillColor(MUTED)
        canvas.setStrokeColor(RULE)
        canvas.setLineWidth(0.4)
        canvas.line(MARGIN_X, MARGIN_BOTTOM - 5 * mm,
                    PAGE_W - MARGIN_X, MARGIN_BOTTOM - 5 * mm)
        canvas.drawString(MARGIN_X, MARGIN_BOTTOM - 10 * mm,
                          "ELEC3544 Data Science with Foundation Models — Group 27")
        canvas.drawRightString(PAGE_W - MARGIN_X, MARGIN_BOTTOM - 10 * mm,
                               f"{canvas.getPageNumber()}")
        canvas.restoreState()

    frame = Frame(MARGIN_X, MARGIN_BOTTOM, FRAME_W,
                  PAGE_H - MARGIN_TOP - MARGIN_BOTTOM, id="body")
    doc.addPageTemplates([PageTemplate(id="main", frames=[frame],
                                       onPage=footer)])
    doc.build(parse(md, st))
    size = os.path.getsize(output) / 1024
    print(f"-> {output}  ({size:.0f} KB)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default=os.path.join(ROOT, "reports", "paper.md"))
    ap.add_argument("--output",
                    default=os.path.join(ROOT, "reports",
                                         "ELEC3544_Group27_Report.pdf"))
    args = ap.parse_args()
    build(args.source, args.output)


if __name__ == "__main__":
    main()
