# -*- coding: utf-8 -*-
"""把 markdown 论文转成 docx（word），保留标题/表格/代码块/列表/图片，处理粗体与行内代码。"""
import re
import sys

from docx import Document
from docx.oxml.ns import qn
from docx.shared import Cm, Pt


def set_font(run, name="Microsoft YaHei", size=None, bold=False):
    run.font.name = name
    try:
        run._element.rPr.rFonts.set(qn("w:eastAsia"), name)
    except Exception:
        pass
    if size:
        run.font.size = Pt(size)
    if bold:
        run.bold = True


def add_rich_text(paragraph, text, size=None, base_bold=False):
    """处理 **粗体**、*斜体*、`行内代码`，去掉 markdown 标记。"""
    # 先保护行内代码
    parts = re.split(r"(\*\*.+?\*\*|\*[^*]+?\*|`[^`]+?`)", text)
    for part in parts:
        if not part:
            continue
        if part.startswith("**") and part.endswith("**") and len(part) > 4:
            run = paragraph.add_run(part[2:-2])
            set_font(run, size=size, bold=True)
        elif part.startswith("`") and part.endswith("`") and len(part) > 2:
            run = paragraph.add_run(part[1:-1])
            run.font.name = "Consolas"
            if size:
                run.font.size = Pt(size - 0.5)
        elif part.startswith("*") and part.endswith("*") and len(part) > 2:
            run = paragraph.add_run(part[1:-1])
            run.italic = True
            set_font(run, size=size, bold=base_bold)
        else:
            run = paragraph.add_run(part)
            set_font(run, size=size, bold=base_bold)


def convert(md_path, docx_path, east_asia="Microsoft YaHei", latin="Calibri"):
    lines = open(md_path, encoding="utf-8").read().split("\n")
    doc = Document()

    style = doc.styles["Normal"]
    style.font.name = latin
    try:
        style.element.rPr.rFonts.set(qn("w:eastAsia"), east_asia)
    except Exception:
        pass
    style.font.size = Pt(10.5)

    i = 0
    in_code = False
    code_buf = []
    table_buf = []
    figures = 0

    while i < len(lines):
        line = lines[i]

        if line.strip().startswith("```"):
            if in_code:
                p = doc.add_paragraph()
                run = p.add_run("\n".join(code_buf))
                run.font.name = "Consolas"
                run.font.size = Pt(9)
                code_buf = []
                in_code = False
            else:
                in_code = True
            i += 1
            continue
        if in_code:
            code_buf.append(line)
            i += 1
            continue

        # 图片
        m_img = re.match(r"^!\[(.*?)\]\((.+?)\)\s*$", line.strip())
        if m_img:
            alt, path = m_img.group(1), m_img.group(2)
            try:
                doc.add_picture(path, width=Cm(15.5))
                cap = doc.add_paragraph()
                run = cap.add_run(alt)
                run.italic = True
                run.font.size = Pt(9)
                figures += 1
            except Exception as exc:
                doc.add_paragraph(f"[图片读取失败: {path} — {exc}]")
            i += 1
            continue

        if line.strip().startswith("|"):
            table_buf.append(line)
            if i + 1 >= len(lines) or not lines[i + 1].strip().startswith("|"):
                rows = [r.strip().strip("|").split("|") for r in table_buf]
                rows = [[c.strip() for c in r] for r in rows]
                rows = [r for r in rows if not all(set(c) <= set("-: ") for c in r)]
                if rows:
                    ncols = max(len(r) for r in rows)
                    t = doc.add_table(rows=len(rows), cols=ncols)
                    t.style = "Table Grid"
                    for ri, row in enumerate(rows):
                        for ci in range(ncols):
                            cell = t.cell(ri, ci)
                            cell.text = ""
                            p = cell.paragraphs[0]
                            add_rich_text(p, row[ci] if ci < len(row) else "", size=9, base_bold=(ri == 0))
                table_buf = []
            i += 1
            continue

        m = re.match(r"^(#{1,4})\s+(.*)", line)
        if m:
            level = len(m.group(1))
            text = m.group(2).strip()
            if level == 1:
                doc.add_heading(text, level=0)
            else:
                doc.add_heading(text, level=level - 1)
            i += 1
            continue

        if line.strip().startswith(">"):
            p = doc.add_paragraph()
            run = p.add_run(line.strip().lstrip(">").strip())
            run.italic = True
            run.font.size = Pt(9)
            i += 1
            continue

        if re.match(r"^[-*]\s+", line.strip()):
            p = doc.add_paragraph(style="List Bullet")
            add_rich_text(p, re.sub(r"^[-*]\s+", "", line.strip()))
            i += 1
            continue
        if re.match(r"^\d+\.\s+", line.strip()):
            p = doc.add_paragraph(style="List Number")
            add_rich_text(p, re.sub(r"^\d+\.\s+", "", line.strip()))
            i += 1
            continue

        if not line.strip():
            i += 1
            continue

        p = doc.add_paragraph()
        add_rich_text(p, line)
        i += 1

    doc.save(docx_path)
    print(f"saved {docx_path}（图片 {figures} 张）")


if __name__ == "__main__":
    src = sys.argv[1]
    dst = sys.argv[2]
    ea = sys.argv[3] if len(sys.argv) > 3 else "Microsoft YaHei"
    convert(src, dst, east_asia=ea)
