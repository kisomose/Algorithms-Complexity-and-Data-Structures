"""
Compiles `report/EROS_Project_Report.md` into a publication-ready Microsoft Word
submission document (`report/EROS_Project_Report.docx`) with:
    - University Cover Page
    - Styled Heading 1 / 2 / 3 hierarchy (TOC-ready)
    - Styled tables with repeating headers and subtle alternating row shading
    - Clean Unicode mathematical notation (converting LaTeX math blocks/inline)
    - Embedded high-resolution architecture diagrams & Milestone 4 charts
    - Shaded monospace code/pseudocode boxes
    - Running headers and Page X of Y footers

Run with:
    python report/build_docx.py
"""

from __future__ import annotations

from pathlib import Path
import re

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor


ROOT = Path(__file__).resolve().parent.parent
REPORT_MD = ROOT / "report" / "EROS_Project_Report.md"
REPORT_DOCX = ROOT / "report" / "EROS_Project_Report.docx"

NAVY_HEX = "1B365D"
BLUE_HEX = "2B5B84"
TEAL_HEX = "008080"
LIGHT_BG_HEX = "F4F7FA"
CODE_BG_HEX = "F5F6F8"
BORDER_HEX = "CBD5E0"

NAVY_RGB = RGBColor(0x1B, 0x36, 0x5D)
BLUE_RGB = RGBColor(0x2B, 0x5B, 0x84)
SLATE_RGB = RGBColor(0x4A, 0x55, 0x68)
BODY_RGB = RGBColor(0x1F, 0x29, 0x37)


def _set_cell_shading(cell, hex_color: str) -> None:
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def _set_cell_margins(cell, top=80, bottom=80, left=110, right=110) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for side, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def _set_table_borders(table, color: str = BORDER_HEX) -> None:
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'  <w:top w:val="single" w:sz="6" w:space="0" w:color="{NAVY_HEX}"/>'
        f'  <w:bottom w:val="single" w:sz="6" w:space="0" w:color="{NAVY_HEX}"/>'
        f'  <w:insideH w:val="single" w:sz="4" w:space="0" w:color="{color}"/>'
        f'  <w:left w:val="none"/>'
        f'  <w:right w:val="none"/>'
        f'  <w:insideV w:val="single" w:sz="4" w:space="0" w:color="E2E8F0"/>'
        f"</w:tblBorders>"
    )
    tblPr.append(borders)


def _add_bottom_border(paragraph, color: str = NAVY_HEX, sz: int = 12) -> None:
    pPr = paragraph._p.get_or_add_pPr()
    pBdr = parse_xml(
        f'<w:pBdr {nsdecls("w")}>'
        f'  <w:bottom w:val="single" w:sz="{sz}" w:space="4" w:color="{color}"/>'
        f"</w:pBdr>"
    )
    pPr.append(pBdr)


def _add_page_number_fields(run_container) -> None:
    """Insert 'Page X of Y' Word XML field codes into a footer paragraph."""
    r1 = run_container.add_run("Page ")
    r1.font.size = Pt(8.5)
    r1.font.color.rgb = SLATE_RGB

    for field_name, suffix in (("PAGE", " of "), ("NUMPAGES", "")):
        r_begin = run_container.add_run()
        fld1 = parse_xml(f'<w:fldChar {nsdecls("w")} w:fldCharType="begin"/>')
        r_begin._r.append(fld1)

        r_instr = run_container.add_run()
        instr = parse_xml(f'<w:instrText {nsdecls("w")} xml:space="preserve"> {field_name} </w:instrText>')
        r_instr._r.append(instr)

        r_sep = run_container.add_run()
        fld2 = parse_xml(f'<w:fldChar {nsdecls("w")} w:fldCharType="separate"/>')
        r_sep._r.append(fld2)

        r_end = run_container.add_run()
        fld3 = parse_xml(f'<w:fldChar {nsdecls("w")} w:fldCharType="end"/>')
        r_end._r.append(fld3)

        if suffix:
            rs = run_container.add_run(suffix)
            rs.font.size = Pt(8.5)
            rs.font.color.rgb = SLATE_RGB


def latex_to_unicode(expr: str) -> str:
    """Convert common LaTeX math expressions to clean, readable Unicode typography."""
    s = expr.strip()
    # Strip spacing & sizing commands
    for cmd in (r"\!", r"\,", r"\;", r"\:", r"\quad", r"\qquad", r"\left", r"\right", r"\big", r"\Big"):
        s = s.replace(cmd, " ")

    # First simplify inner brace commands so \frac{...}{...} has no nested braces
    s = re.sub(r"\\(?:text|mathrm|mathbf)\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"\\sqrt\{([^{}]+)\}", r"√(\1)", s)
    s = re.sub(r"\\hat\{([^{}]+)\}", r"\1̂", s)
    s = re.sub(r"\\bar\{([^{}]+)\}", r"\1̄", s)
    s = re.sub(r"\\binom\{([^{}]+)\}\{([^{}]+)\}", r"C(\1, \2)", s)
    s = re.sub(r"_\{([^{}]+)\}", r"_\1", s)
    s = re.sub(r"\^\{([^{}]+)\}", r"^(\1)", s)

    # Now handle \frac{a}{b} -> (a) / (b) (iteratively for any remaining nesting)
    for _ in range(5):
        if r"\frac{" not in s:
            break
        s_new = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1) / (\2)", s)
        if s_new == s:
            break
        s = s_new

    # Handle \begin{cases}...\end{cases}
    s = s.replace(r"\begin{cases}", "{ ").replace(r"\end{cases}", " }").replace(r"\\", " ; ").replace("&", " ")

    replacements = [
        (r"\Theta", "Θ"),
        (r"\Omega", "Ω"),
        (r"\Delta", "Δ"),
        (r"\Sigma", "Σ"),
        (r"\alpha", "α"),
        (r"\beta", "β"),
        (r"\gamma", "γ"),
        (r"\lambda", "λ"),
        (r"\mu", "μ"),
        (r"\nu", "ν"),
        (r"\sigma", "σ"),
        (r"\kappa", "κ"),
        (r"\le", "≤"),
        (r"\ge", "≥"),
        (r"\ll", "≪"),
        (r"\gg", "≫"),
        (r"\neq", "≠"),
        (r"\approx", "≈"),
        (r"\sim", "~"),
        (r"\times", "×"),
        (r"\cdot", "·"),
        (r"\pm", "±"),
        (r"\infty", "∞"),
        (r"\to", "→"),
        (r"\rightarrow", "→"),
        (r"\implies", "⇒"),
        (r"\in", "∈"),
        (r"\notin", "∉"),
        (r"\subset", "⊂"),
        (r"\subseteq", "⊆"),
        (r"\setminus", " \\ "),
        (r"\cup", "∪"),
        (r"\sum", "Σ"),
        (r"\min", "min"),
        (r"\max", "max"),
        (r"\log", "log"),
        (r"\deg", "deg"),
        (r"\lfloor", "⌊"),
        (r"\rfloor", "⌋"),
        (r"\mathbb{Z}^+", "ℤ⁺"),
        (r"\dots", "…"),
        (r"\circ", "°"),
        (r"\_", "_"),
        (r"\%", "%"),
        (r"\{", "{"),
        (r"\}", "}"),
    ]
    for old, new in replacements:
        s = s.replace(old, new)

    # Clean simple brace groupings like 2^{k-1} or _{i}
    s = re.sub(r"\^\{([^{}]+)\}", r"^(\1)", s)
    s = re.sub(r"_\{([^{}]+)\}", r"_\1", s)
    # Remove single-char parens around simple exponents e.g. ^(2) -> ²
    sup_map = {"0": "⁰", "1": "¹", "2": "²", "3": "³", "k": "ᵏ", "n": "ⁿ", "+": "⁺"}
    for ch, sup in sup_map.items():
        s = s.replace(f"^({ch})", sup).replace(f"^{ch}", sup)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def add_formatted_runs(paragraph, text: str, base_size: float = 10.0, base_color: RGBColor = BODY_RGB) -> None:
    """Parse inline Markdown (**bold**, *italic*, `code`, $math$, <br>) into Word runs."""
    # Replace HTML line breaks first
    segments = text.split("<br>")
    for seg_idx, seg in enumerate(segments):
        if seg_idx > 0:
            paragraph.add_run().add_break()

        # Tokenize inline bold, italic, code, and inline math
        token_re = re.compile(r"(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`|\$[^$]+\$)")
        pos = 0
        for m in token_re.finditer(seg):
            if m.start() > pos:
                r = paragraph.add_run(seg[pos : m.start()])
                r.font.size = Pt(base_size)
                r.font.color.rgb = base_color
            tok = m.group(0)
            if tok.startswith("**") and tok.endswith("**"):
                inner = tok[2:-2]
                # Recursively handle math inside bold if present
                inner = re.sub(r"\$([^$]+)\$", lambda mm: latex_to_unicode(mm.group(1)), inner)
                r = paragraph.add_run(inner)
                r.bold = True
                r.font.size = Pt(base_size)
                r.font.color.rgb = base_color
            elif tok.startswith("*") and tok.endswith("*"):
                inner = re.sub(r"\$([^$]+)\$", lambda mm: latex_to_unicode(mm.group(1)), tok[1:-1])
                r = paragraph.add_run(inner)
                r.italic = True
                r.font.size = Pt(base_size)
                r.font.color.rgb = base_color
            elif tok.startswith("`") and tok.endswith("`"):
                r = paragraph.add_run(tok[1:-1])
                r.font.name = "Consolas"
                r.font.size = Pt(max(8.5, base_size - 0.8))
                r.font.color.rgb = NAVY_RGB
            elif tok.startswith("$") and tok.endswith("$"):
                r = paragraph.add_run(latex_to_unicode(tok[1:-1]))
                r.font.name = "Cambria Math"
                r.font.size = Pt(base_size)
                r.font.color.rgb = NAVY_RGB
            pos = m.end()

        if pos < len(seg):
            r = paragraph.add_run(seg[pos:])
            r.font.size = Pt(base_size)
            r.font.color.rgb = base_color


def add_cover_page(doc: Document) -> None:
    """Create a clean academic cover page for Uganda Christian University submission."""
    p_inst = doc.add_paragraph()
    p_inst.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_inst.paragraph_format.space_before = Pt(36)
    r = p_inst.add_run("UGANDA CHRISTIAN UNIVERSITY")
    r.bold = True
    r.font.size = Pt(16)
    r.font.color.rgb = NAVY_RGB

    p_fac = doc.add_paragraph()
    p_fac.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_fac.paragraph_format.space_after = Pt(24)
    r = p_fac.add_run("Faculty of Engineering, Design and Technology\nDepartment of Computing & Technology")
    r.font.size = Pt(11.5)
    r.font.color.rgb = SLATE_RGB

    # Accent banner box
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = tbl.cell(0, 0)
    _set_cell_shading(cell, NAVY_HEX)
    _set_cell_margins(cell, top=220, bottom=220, left=260, right=260)
    cp = cell.paragraphs[0]
    cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_course = cp.add_run("CSC8202: ALGORITHMS, COMPLEXITY AND DATA STRUCTURES\n")
    r_course.font.size = Pt(11)
    r_course.font.color.rgb = RGBColor(0xA3, 0xD5, 0xD3)
    r_course.bold = True

    r_title = cp.add_run(
        "\nDesigning an Intelligent Disaster Response and Emergency\n"
        "Resource Allocation System for Uganda\n"
    )
    r_title.font.size = Pt(19)
    r_title.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
    r_title.bold = True

    r_sub = cp.add_run("\nEmergency Response Optimization System (EROS)\nProject-Based Examination Report (Milestones 1–5)")
    r_sub.font.size = Pt(12)
    r_sub.font.color.rgb = RGBColor(0xE2, 0xE8, 0xF0)

    p_sp = doc.add_paragraph()
    p_sp.paragraph_format.space_before = Pt(28)

    # Metadata summary table
    meta_rows = [
        ("Assessment", "Project-Based Examination — Advent 2026 Semester (100 Marks)"),
        ("Core Deliverable", "EROS Modular Algorithmic Platform, Benchmarks & Technical Report"),
        ("Source Repository", "https://github.com/kisomose/Algorithms-Complexity-and-Data-Structures"),
        ("Implementation Stack", "Python 3.14 (First-Principles Data Structures, NumPy, Matplotlib, Pytest)"),
        ("Milestones Covered", "M1 (20%) • M2 (30%) • M3 (20%) • M4 (20%) • M5 (10%)"),
        ("Referencing Style", "IEEE Numbered Citation Style [1]–[15]"),
        ("Verification Status", "8/8 Automated Algorithmic Tests Passing • 5 Controlled Benchmarks Complete"),
    ]
    mtbl = doc.add_table(rows=len(meta_rows), cols=2)
    mtbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    _set_table_borders(mtbl)
    for idx, (k, v) in enumerate(meta_rows):
        row = mtbl.rows[idx]
        c0, c1 = row.cells[0], row.cells[1]
        c0.width = Inches(2.0)
        c1.width = Inches(4.4)
        _set_cell_margins(c0, top=75, bottom=75, left=120, right=100)
        _set_cell_margins(c1, top=75, bottom=75, left=120, right=100)
        if idx % 2 == 0:
            _set_cell_shading(c0, LIGHT_BG_HEX)
            _set_cell_shading(c1, LIGHT_BG_HEX)
        p0 = c0.paragraphs[0]
        r0 = p0.add_run(k)
        r0.bold = True
        r0.font.size = Pt(9.5)
        r0.font.color.rgb = NAVY_RGB
        p1 = c1.paragraphs[0]
        r1 = p1.add_run(v)
        r1.font.size = Pt(9.5)
        r1.font.color.rgb = BODY_RGB

    doc.add_page_break()


def add_code_block(doc: Document, code_lines: list[str]) -> None:
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = tbl.cell(0, 0)
    _set_cell_shading(cell, CODE_BG_HEX)
    _set_cell_margins(cell, top=100, bottom=100, left=140, right=140)
    tcPr = cell._tc.get_or_add_tcPr()
    tcBorders = parse_xml(
        f'<w:tcBorders {nsdecls("w")}>'
        f'  <w:left w:val="single" w:sz="18" w:space="0" w:color="{TEAL_HEX}"/>'
        f'  <w:top w:val="single" w:sz="4" w:space="0" w:color="E2E8F0"/>'
        f'  <w:right w:val="single" w:sz="4" w:space="0" w:color="E2E8F0"/>'
        f'  <w:bottom w:val="single" w:sz="4" w:space="0" w:color="E2E8F0"/>'
        f"</w:tcBorders>"
    )
    tcPr.append(tcBorders)

    p = cell.paragraphs[0]
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.line_spacing = 1.08
    r = p.add_run("\n".join(code_lines))
    r.font.name = "Consolas"
    r.font.size = Pt(8.2)
    r.font.color.rgb = RGBColor(0x1E, 0x29, 0x3B)

    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(4)


def add_display_math(doc: Document, expr: str) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(5)
    p.paragraph_format.space_after = Pt(6)
    r = p.add_run(latex_to_unicode(expr))
    r.font.name = "Cambria Math"
    r.font.size = Pt(10.5)
    r.font.color.rgb = NAVY_RGB


def _split_markdown_table_row(raw: str) -> list[str]:
    """Split a Markdown table row by '|' while ignoring pipes inside inline $...$ math."""
    s = raw.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|"):
        s = s[:-1]
    cells: list[str] = []
    buf: list[str] = []
    in_math = False
    for ch in s:
        if ch == "$":
            in_math = not in_math
            buf.append(ch)
        elif ch == "|" and not in_math:
            cells.append("".join(buf).strip())
            buf = []
        else:
            buf.append(ch)
    cells.append("".join(buf).strip())
    return cells


def add_markdown_table(doc: Document, table_lines: list[str]) -> None:
    parsed_rows = []
    for i, raw in enumerate(table_lines):
        # Skip separator row | :--- | ---: |
        if i == 1 and re.match(r"^\s*\|[\s:\-\|]+\|\s*$", raw):
            continue
        cells = _split_markdown_table_row(raw)
        parsed_rows.append(cells)

    if not parsed_rows:
        return

    n_cols = len(parsed_rows[0])
    tbl = doc.add_table(rows=len(parsed_rows), cols=n_cols)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    _set_table_borders(tbl)

    # Compact font size for wide numeric benchmark tables
    font_sz = 8.0 if n_cols >= 8 else (8.6 if n_cols >= 5 else 9.2)

    for r_idx, row_vals in enumerate(parsed_rows):
        row = tbl.rows[r_idx]
        trPr = row._tr.get_or_add_trPr()
        trPr.append(parse_xml(f'<w:cantSplit {nsdecls("w")}/>'))
        if r_idx == 0:
            trPr.append(parse_xml(f'<w:tblHeader {nsdecls("w")}/>'))

        for c_idx in range(n_cols):
            val = row_vals[c_idx] if c_idx < len(row_vals) else ""
            cell = row.cells[c_idx]
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            _set_cell_margins(cell, top=55, bottom=55, left=75, right=75)
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.12

            if r_idx == 0:
                _set_cell_shading(cell, NAVY_HEX)
                add_formatted_runs(p, val, base_size=font_sz, base_color=RGBColor(0xFF, 0xFF, 0xFF))
                for run in p.runs:
                    run.bold = True
            else:
                if r_idx % 2 == 0:
                    _set_cell_shading(cell, LIGHT_BG_HEX)
                add_formatted_runs(p, val, base_size=font_sz, base_color=BODY_RGB)

    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(4)


def build_docx() -> None:
    doc = Document()

    # Page layout: A4/Letter comfortable margins (0.8 in)
    for sec in doc.sections:
        sec.top_margin = Inches(0.8)
        sec.bottom_margin = Inches(0.8)
        sec.left_margin = Inches(0.8)
        sec.right_margin = Inches(0.8)
        sec.different_first_page_header_footer = True

        # Running Header (pages 2+)
        hdr = sec.header.paragraphs[0]
        hdr.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        rh = hdr.add_run("CSC8202: Algorithms, Complexity & Data Structures  |  EROS Project Report (Uganda)")
        rh.font.size = Pt(8.5)
        rh.font.color.rgb = SLATE_RGB
        _add_bottom_border(hdr, color=BORDER_HEX, sz=4)

        # Running Footer (pages 2+)
        ftr = sec.footer.paragraphs[0]
        ftr.alignment = WD_ALIGN_PARAGRAPH.CENTER
        _add_page_number_fields(ftr)

    # Configure default Normal style
    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(10.0)
    normal.font.color.rgb = BODY_RGB
    normal.paragraph_format.line_spacing = 1.15
    normal.paragraph_format.space_after = Pt(4)

    # Configure Heading styles
    h1 = doc.styles["Heading 1"]
    h1.font.name = "Calibri"
    h1.font.size = Pt(14.5)
    h1.font.bold = True
    h1.font.color.rgb = NAVY_RGB
    h1.paragraph_format.space_before = Pt(14)
    h1.paragraph_format.space_after = Pt(6)
    h1.paragraph_format.keep_with_next = True

    h2 = doc.styles["Heading 2"]
    h2.font.name = "Calibri"
    h2.font.size = Pt(12.0)
    h2.font.bold = True
    h2.font.color.rgb = BLUE_RGB
    h2.paragraph_format.space_before = Pt(10)
    h2.paragraph_format.space_after = Pt(4)
    h2.paragraph_format.keep_with_next = True

    h3 = doc.styles["Heading 3"]
    h3.font.name = "Calibri"
    h3.font.size = Pt(10.5)
    h3.font.bold = True
    h3.font.color.rgb = RGBColor(0x00, 0x66, 0x66)
    h3.paragraph_format.space_before = Pt(7)
    h3.paragraph_format.space_after = Pt(3)
    h3.paragraph_format.keep_with_next = True

    add_cover_page(doc)

    lines = REPORT_MD.read_text(encoding="utf-8").splitlines()
    i = 0
    # Skip top markdown title & metadata header (already on Cover Page) until Executive Summary
    while i < len(lines) and not lines[i].startswith("## Executive Summary"):
        i += 1

    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        if not stripped or stripped == "---":
            i += 1
            continue

        # Code block
        if stripped.startswith("```"):
            i += 1
            code_buf = []
            while i < len(lines) and not lines[i].strip().startswith("```"):
                code_buf.append(lines[i])
                i += 1
            i += 1  # skip closing ```
            add_code_block(doc, code_buf)
            continue

        # Display math block $$...$$
        if stripped.startswith("$$"):
            if stripped.endswith("$$") and len(stripped) > 4:
                add_display_math(doc, stripped[2:-2])
                i += 1
            else:
                math_lines = [stripped[2:]]
                i += 1
                while i < len(lines) and not lines[i].strip().endswith("$$"):
                    math_lines.append(lines[i].strip())
                    i += 1
                if i < len(lines):
                    math_lines.append(lines[i].strip()[:-2])
                    i += 1
                add_display_math(doc, " ".join(math_lines))
            continue

        # Table block
        if stripped.startswith("|") and stripped.endswith("|"):
            tbl_lines = []
            while i < len(lines) and lines[i].strip().startswith("|") and lines[i].strip().endswith("|"):
                tbl_lines.append(lines[i])
                i += 1
            add_markdown_table(doc, tbl_lines)
            continue

        # Image embed ![alt](path)
        img_m = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", stripped)
        if img_m:
            rel_path = img_m.group(2)
            img_path = (REPORT_MD.parent / rel_path).resolve()
            if img_path.exists():
                p_img = doc.add_paragraph()
                p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p_img.paragraph_format.space_before = Pt(6)
                p_img.paragraph_format.space_after = Pt(2)
                p_img.paragraph_format.keep_with_next = True
                # Slightly narrower for tall map figure so it fits nicely with caption
                width_in = 5.4 if "uganda_network_map" in img_path.name else 6.45
                p_img.add_run().add_picture(str(img_path), width=Inches(width_in))
            i += 1
            # Check if next line is italic caption *Figure ...*
            if i < len(lines) and lines[i].strip().startswith("*") and lines[i].strip().endswith("*"):
                cap_p = doc.add_paragraph()
                cap_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                cap_p.paragraph_format.space_after = Pt(8)
                add_formatted_runs(cap_p, lines[i].strip(), base_size=8.8, base_color=SLATE_RGB)
                i += 1
            continue

        # Headings
        if stripped.startswith("# "):
            title_txt = stripped[2:].strip()
            # Start each Milestone on a fresh page (except if right after cover)
            if title_txt.startswith("MILESTONE ") or title_txt.startswith("GENERAL SUBMISSION") or title_txt == "References":
                doc.add_page_break()
            p = doc.add_heading(title_txt, level=1)
            _add_bottom_border(p, color=NAVY_HEX, sz=8)
            i += 1
            continue
        if stripped.startswith("## "):
            doc.add_heading(stripped[3:].strip(), level=2)
            i += 1
            continue
        if stripped.startswith("### "):
            doc.add_heading(stripped[4:].strip(), level=3)
            i += 1
            continue

        # Bullet points
        if stripped.startswith("* ") or stripped.startswith("- "):
            p = doc.add_paragraph(style="List Bullet")
            p.paragraph_format.space_after = Pt(2.5)
            p.paragraph_format.line_spacing = 1.13
            add_formatted_runs(p, stripped[2:].strip(), base_size=9.8)
            i += 1
            continue

        # Numbered lists (1. ..., 2. ...)
        num_m = re.match(r"^(\d+)\.\s+(.*)$", stripped)
        if num_m:
            p = doc.add_paragraph(style="List Number")
            p.paragraph_format.space_after = Pt(2.5)
            p.paragraph_format.line_spacing = 1.13
            add_formatted_runs(p, num_m.group(2).strip(), base_size=9.8)
            i += 1
            continue

        # IEEE reference items [1] ...
        if re.match(r"^\[\d+\]\s+", stripped):
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Inches(0.35)
            p.paragraph_format.first_line_indent = Inches(-0.35)
            p.paragraph_format.space_after = Pt(3.5)
            p.paragraph_format.line_spacing = 1.12
            add_formatted_runs(p, stripped, base_size=9.2)
            i += 1
            continue

        # Regular paragraph
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(4.5)
        add_formatted_runs(p, stripped, base_size=10.0)
        i += 1

    doc.save(REPORT_DOCX)
    print(f"Successfully built Word report: {REPORT_DOCX} ({REPORT_DOCX.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    build_docx()
