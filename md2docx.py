#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""把这份 markdown 转成朴素格式的 docx(标题/正文/表格)，不使用花哨样式。"""
import re
import sys

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Pt, RGBColor


def set_base_font(doc):
    st = doc.styles["Normal"]
    st.font.name = "Times New Roman"
    st.font.size = Pt(10.5)
    st.element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")


def clean(s):
    return s.replace("`", "")


def add_heading_plain(doc, text, level):
    h = doc.add_heading(clean(text), level=level)
    for r in h.runs:
        r.font.color.rgb = RGBColor(0, 0, 0)
        r.font.name = "Times New Roman"
        r._element.rPr.rFonts.set(qn("w:eastAsia"), "黑体")
    return h


def add_table(doc, rows):
    t = doc.add_table(rows=len(rows), cols=len(rows[0]))
    t.style = "Table Grid"
    for i, row in enumerate(rows):
        for j, cell in enumerate(row):
            c = t.cell(i, j)
            c.text = cell
            for p in c.paragraphs:
                for r in p.runs:
                    r.font.size = Pt(10)
                    r.font.name = "Times New Roman"
                    r._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
                    if i == 0:
                        r.font.bold = True
    return t


def convert(md_path, out_path):
    lines = open(md_path, encoding="utf-8").read().splitlines()
    doc = Document()
    set_base_font(doc)
    i = 0
    while i < len(lines):
        ln = lines[i].rstrip()
        if not ln.strip():
            i += 1
            continue
        if ln.strip().startswith("|"):
            block = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                block.append(lines[i].strip())
                i += 1
            rows = []
            for b in block:
                if re.match(r"^\|[\s\-:|]+\|$", b):
                    continue
                rows.append([c.strip() for c in b.strip("|").split("|")])
            if rows:
                add_table(doc, rows)
            continue
        if ln.startswith("### "):
            add_heading_plain(doc, ln[4:], 3)
        elif ln.startswith("## "):
            add_heading_plain(doc, ln[3:], 2)
        elif ln.startswith("# "):
            add_heading_plain(doc, ln[2:], 1)
        else:
            p = doc.add_paragraph(clean(ln))
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        i += 1
    doc.save(out_path)
    print(f"已生成: {out_path}")


if __name__ == "__main__":
    convert(sys.argv[1], sys.argv[2])
