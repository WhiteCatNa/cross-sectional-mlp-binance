"""Automated double-blind and structural tests for the ESWA submission kit."""
from __future__ import annotations

import re
from pathlib import Path
from zipfile import ZipFile

from docx import Document
from lxml import etree

ROLE = Path(__file__).resolve().parents[1]
SUB = ROLE / "paper_eswa" / "submission_eswa"
FORBIDDEN_ID = re.compile(r"\b(?:Zhiwei|Jiang|Anhui|Railway|WhiteCatNa|1103540398)\b", re.IGNORECASE)


def test_all_seven_submission_files_exist():
    expected = (
        "01_Cover_Letter.docx",
        "02_Title_Page.docx",
        "03_Manuscript_Anonymized.docx",
        "04_Highlights.docx",
        "05_Declaration_of_Interest.docx",
        "06_ESWA_LaTeX_Anonymized.zip",
        "07_Editorial_Manager_Form_Guide.md",
    )
    for name in expected:
        p = SUB / name
        assert p.is_file() and p.stat().st_size > 0, name


def test_blinded_docx_files_have_zero_identity_leaks_or_metadata():
    for name in ("03_Manuscript_Anonymized.docx", "04_Highlights.docx"):
        p = SUB / name
        with ZipFile(p, "r") as zf:
            assert zf.testzip() is None
            for member in zf.namelist():
                if member.endswith((".xml", ".rels")):
                    root = etree.fromstring(zf.read(member))
                    text = "\n".join(root.itertext())
                    assert not FORBIDDEN_ID.search(text), f"Identity leak in {name}:{member}"
                    if member.startswith("word/"):
                        assert not re.search(r"\\[A-Za-z]+|\\[\[\](){}]", text), f"Raw LaTeX in {name}:{member}"
        doc = Document(p)
        assert doc.core_properties.author == ""
        assert doc.core_properties.last_modified_by == ""


def test_blinded_manuscript_and_highlights_structure():
    doc = Document(SUB / "03_Manuscript_Anonymized.docx")
    assert len(doc.tables) == 4
    assert len(doc.inline_shapes) == 6
    assert sum(bool(p.text.strip()) for p in doc.paragraphs) >= 50
    hl = Document(SUB / "04_Highlights.docx")
    bullets = [p.text.strip() for p in hl.paragraphs if p.style.name == "List Bullet"]
    assert len(bullets) == 4
    assert all(len(b) <= 85 for b in bullets)


def test_flat_latex_zip_is_blinded_and_complete():
    with ZipFile(SUB / "06_ESWA_LaTeX_Anonymized.zip", "r") as zf:
        assert zf.testzip() is None
        names = set(zf.namelist())
        assert "manuscript_anonymized.tex" in names
        assert "title_page.tex" in names
        assert "references.bib" in names
        pdfs = [n for n in names if n.endswith(".pdf")]
        assert len(pdfs) == 6 and all("/" not in n for n in pdfs)
        anon_tex = zf.read("manuscript_anonymized.tex").decode("utf-8")
        assert not FORBIDDEN_ID.search(anon_tex)
        assert "{figures/" not in anon_tex
        title_tex = zf.read("title_page.tex").decode("utf-8")
        assert "Independent Researcher" in title_tex
        assert "Zhiwei Jiang" in title_tex
