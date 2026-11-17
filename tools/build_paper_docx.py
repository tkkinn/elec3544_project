#!/usr/bin/env python3
"""Render `reports/paper.md` to a Word document.

Uses the same markdown subset as `build_paper_pdf.py` so the two outputs stay
identical in content and only differ in presentation layer.

Usage:
    python tools/build_paper_docx.py
    python tools/build_paper_docx.py --source reports/paper.md --output x.docx
"""
from __future__ import annotations

import argparse
import os
import re
import sys

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

ACCENT = RGBColor(0x17, 0x36, 0x5D)
MUTED = RGBColor(0x52, 0x65, 0x79)
BODY_FONT = "Calibri"
MONO_FONT = "Consolas"


# --------------------------------------------------------------------------- #
def setup(doc: Document) -> None:
    section = doc.sections[0]
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(2.0)
    section.bottom_margin = Cm(1.8)
    section.left_margin = Cm(2.0)
    section.right_margin = Cm(2.0)

    normal = doc.styles["Normal"]
    normal.font.name = BODY_FONT
    normal.font.size = Pt(10)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.15

    for name, size, before, after in (("Heading 1", 14, 14, 6),
                                      ("Heading 2", 11.5, 10, 4)):
        style = doc.styles[name]
        style.font.name = BODY_FONT
        style.font.size = Pt(size)
        style.font.color.rgb = ACCENT
        style.paragraph_format.space_before = Pt(before)
        style.paragraph_format.space_after = Pt(after)
        style.font.italic = False

    title = doc.styles["Title"]
    title.font.name = BODY_FONT
    title.font.size = Pt(19)
    title.font.color.rgb = ACCENT
    title.paragraph_format.space_after = Pt(4)


def add_page_footer(doc: Document) -> None:
    footer = doc.sections[0].footer
    para = footer.paragraphs[0]
    para.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    run = para.add_run()
    run.font.size = Pt(8)
    run.font.color.rgb = MUTED
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = "PAGE"
    fld_sep = OxmlElement("w:fldChar")
    fld_sep.set(qn("w:fldCharType"), "separate")
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    run._r.append(fld_begin)
    run._r.append(instr)
    run._r.append(fld_sep)
    run._r.append(fld_end)


def shade(cell, hex_color: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_color)
    tc_pr.append(shd)


def add_runs(par, text: str, size: float | None = None,
             color: RGBColor | None = None) -> None:
    for token in re.split(r"(\*\*.+?\*\*|`.+?`)", text):
        if not token:
            continue
        if token.startswith("**") and token.endswith("**"):
            run = par.add_run(token[2:-2])
            run.bold = True
        elif token.startswith("`") and token.endswith("`"):
            run = par.add_run(token[1:-1])
            run.font.name = MONO_FONT
            run.font.size = Pt((size or 10) - 1.2)
        else:
            run = par.add_run(token)
        if size:
            run.font.size = Pt(size)
        if color:
            run.font.color.rgb = color


def add_table(doc: Document, rows: list[list[str]]) -> None:
    header, body = rows[0], rows[1:]
    table = doc.add_table(rows=1, cols=len(header))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = True

    for i, text in enumerate(header):
        cell = table.rows[0].cells[i]
        cell.text = ""
        par = cell.paragraphs[0]
        par.paragraph_format.space_after = Pt(1)
        add_runs(par, text.replace("**", ""), size=8.5)
        for run in par.runs:
            run.bold = True
            run.font.color.rgb = ACCENT
        shade(cell, "EEF3F9")

    for row in body:
        cells = table.add_row().cells
        for i, text in enumerate(row[:len(header)]):
            cells[i].text = ""
            par = cells[i].paragraphs[0]
            par.paragraph_format.space_after = Pt(1)
            add_runs(par, text, size=8.5)

    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def add_figure(doc: Document, path: str, caption: str) -> None:
    full = path if os.path.isabs(path) else os.path.join(ROOT, path)
    if not os.path.exists(full):
        print(f"[warn] missing figure: {path}", file=sys.stderr)
        return
    doc.add_picture(full, width=Cm(15.4))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_runs(cap, caption, size=8, color=MUTED)
    for run in cap.runs:
        run.italic = True


def add_code(doc: Document, lines: list[str]) -> None:
    for i, line in enumerate(lines):
        par = doc.add_paragraph()
        par.paragraph_format.space_after = Pt(0 if i < len(lines) - 1 else 8)
        par.paragraph_format.left_indent = Cm(0.4)
        run = par.add_run(line or " ")
        run.font.name = MONO_FONT
        run.font.size = Pt(8)
        run.font.color.rgb = RGBColor(0x24, 0x3B, 0x53)
        p_pr = par._p.get_or_add_pPr()
        shd = OxmlElement("w:shd")
        shd.set(qn("w:val"), "clear")
        shd.set(qn("w:fill"), "F7F9FC")
        p_pr.append(shd)


# --------------------------------------------------------------------------- #
def build(source: str, output: str) -> None:
    md = open(source, encoding="utf-8").read()
    doc = Document()
    setup(doc)
    add_page_footer(doc)

    lines = md.splitlines()
    i = 0
    first_h1 = True
    meta_done = False

    while i < len(lines):
        raw = lines[i]
        stripped = raw.strip()

        if not stripped:
            i += 1
            continue

        if stripped.startswith("```"):
            i += 1
            block = []
            while i < len(lines) and not lines[i].strip().startswith("```"):
                block.append(lines[i])
                i += 1
            i += 1
            add_code(doc, block)
            continue

        if stripped.startswith("!["):
            m = re.match(r"!\[(.*?)\]\((.*?)\)", stripped)
            if m:
                add_figure(doc, m.group(2), m.group(1))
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
                add_table(doc, rows)
            continue

        if stripped.startswith("### "):
            doc.add_heading(stripped[4:].replace("**", ""), level=2)
            i += 1
            continue

        if stripped.startswith("## "):
            doc.add_heading(stripped[3:].replace("**", ""), level=1)
            i += 1
            continue

        if stripped.startswith("# "):
            if first_h1:
                doc.add_paragraph(stripped[2:].replace("**", ""), style="Title")
                first_h1 = False
            else:
                doc.add_heading(stripped[2:], level=1)
            i += 1
            continue

        if stripped.startswith("- "):
            while i < len(lines) and lines[i].strip().startswith("- "):
                par = doc.add_paragraph(style="List Bullet")
                par.paragraph_format.space_after = Pt(2)
                add_runs(par, lines[i].strip()[2:])
                i += 1
            continue

        if re.match(r"^\d+\.\s", stripped):
            while i < len(lines) and re.match(r"^\d+\.\s", lines[i].strip()):
                par = doc.add_paragraph(style="List Number")
                par.paragraph_format.space_after = Pt(2)
                add_runs(par, lines[i].strip())
                i += 1
            continue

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
        if not meta_done and ("Group 27" in text or text.startswith("ELEC3544")):
            par = doc.add_paragraph()
            add_runs(par, text, size=9.5, color=MUTED)
            if text.startswith("ELEC3544"):
                meta_done = True
            continue
        par = doc.add_paragraph()
        par.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        add_runs(par, text)

    doc.core_properties.title = ("Predicting Agentic Output Token Length "
                                 "Before Execution")
    doc.core_properties.author = "Group 27: YUAN XUSHI, Tam Kin Ming"
    doc.save(output)
    print(f"-> {output}  ({os.path.getsize(output)/1024:.0f} KB)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default=os.path.join(ROOT, "reports", "paper.md"))
    ap.add_argument("--output",
                    default=os.path.join(ROOT, "reports",
                                         "ELEC3544_Group27_Report.docx"))
    args = ap.parse_args()
    build(args.source, args.output)


if __name__ == "__main__":
    main()
