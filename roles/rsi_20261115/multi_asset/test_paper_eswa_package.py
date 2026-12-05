"""Check the ESWA manuscript and Word preview against the archived ledgers."""

import hashlib
import importlib.util
import json
import re
import sys
from pathlib import Path
from zipfile import ZipFile

import pytest
from docx import Document
from lxml import etree

ROLE = Path(__file__).resolve().parents[1]
PAPER = ROLE / "paper_eswa"
RUNS = ROLE / "runs"
FIGURES = PAPER / "figures"
PREVIEW = PAPER / "manuscript_eswa_preview.docx"
INVALID_TEXT = re.compile(
    r"\b(?:TODO|TBD|XXX|FIXME|ChatGPT|Claude|Codex|Antigravity|OpenAI|Anthropic|"
    r"Co-Authored-By)\b|\?\?", re.IGNORECASE
)
# The Elsevier generative-AI declaration must name the tools used; everything else must not.
AI_DECLARATION_TEX = re.compile(
    r"\\section\*\{Declaration of generative AI and AI-assisted technologies in the writing process\}.*?"
    r"(?=\\bibliographystyle)", re.S
)
AI_DECLARATION_TEXT = re.compile(
    r"Declaration of generative AI and AI-assisted technologies in the writing process.*?(?=References)", re.S
)


def strip_ai_declaration_tex(text):
    return AI_DECLARATION_TEX.sub("", text)


def strip_ai_declaration_text(text):
    return AI_DECLARATION_TEXT.sub("", text)


@pytest.fixture(scope="module")
def tex():
    return (PAPER / "manuscript.tex").read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def builder():
    script = PAPER / "build_docx_preview.py"
    spec = importlib.util.spec_from_file_location("eswa_preview_builder", script)
    module = importlib.util.module_from_spec(spec)
    # The manuscript package is limited to the expressly named deliverables.
    previous = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = previous
    return module


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_deliverables_and_figures_exist():
    for name in ("manuscript.tex", "references.bib", "build_docx_preview.py",
                 "manuscript_eswa_preview.docx", "paper_auxiliary_metrics.json",
                 "paper_score_forensics_2022.json", "paper_figures.sha256"):
        assert (PAPER / name).is_file(), name
    for suffix in ("pdf", "png"):
        files = list(FIGURES.glob(f"fig*.{suffix}"))
        assert len(files) == 6
        assert {re.match(r"fig(\d)_", path.name)[1] for path in files} == set("123456")


def test_frozen_input_hashes():
    entries = dict(
        (name, digest) for digest, name in (
            line.split(maxsplit=1) for line in (PAPER / "paper_figures.sha256").read_text().splitlines()
        )
    )
    assert len(entries) == 15
    for name, expected in entries.items():
        assert sha256(PAPER / name) == expected, name
    assert sha256(RUNS / "paper_external_baselines_results.json") == (
        "adbd30669413e335dcf6035e6205570b7d81f2f42ff6e1d8ac9996e20baef1d8"
    )
    assert sha256(PAPER / "paper_score_forensics_2022.json") == (
        "8868fbf9ba3d271440b04b88daf1238b1cfb13260c20e3896ad2630f4a2af222"
    )
    assert sha256(PAPER / "references.bib") == (
        "d64f54637661d29272e6e87bfac281aa2da8b9fb5b1ab9556dc7920d998e3cb2"
    )
    for name, expected in read(PAPER / "paper_auxiliary_metrics.json")["result_sources_sha256"].items():
        assert sha256(RUNS / name) == expected, name


def test_citations_and_references(tex, builder):
    keys = set(re.findall(r"(?m)^@\w+\{([^,]+),", (PAPER / "references.bib").read_text()))
    cited = {key.strip() for keys in re.findall(
        r"\\cite(?:p|t|alp|alt)?(?:\[[^\]]*\]){0,2}\{([^{}]+)\}", tex
    ) for key in keys.split(",")}
    assert len(keys) == 40
    assert 32 <= len(cited) <= 40
    assert cited <= keys
    assert r"\bibliographystyle{elsarticle-harv}" in tex
    assert r"\bibliography{references}" in tex
    document = Document(PREVIEW)
    references = [p.text for p in document.paragraphs if p.style.name == "Harvard Reference"]
    expected = {builder.harvard(builder.bibliography()[key]) for key in cited}
    assert len(references) == len(cited)
    assert set(references) == expected
    prose = "\n".join(p.text for p in document.paragraphs)
    assert "Cong et al. (2026)" in prose
    assert "Wood et al. (2021)" in prose


def test_figure_links_and_numbering(tex):
    paths = re.findall(r"\\includegraphics(?:\[[^\]]+\])?\{([^{}]+)\}", tex)
    assert len(paths) == 6
    assert {re.search(r"/fig(\d)_", path)[1] for path in paths} == set("123456")
    for path in paths:
        figure = PAPER / path
        assert figure.suffix == ".pdf" and figure.is_file()
        assert figure.with_suffix(".png").is_file()
    labels = re.findall(r"\\label\{([^{}]+)\}", tex)
    assert len(set(labels)) == len(labels)
    assert set(re.findall(r"\\ref\{([^{}]+)\}", tex)) <= set(labels)


def test_exactly_four_short_highlights(tex):
    block = re.search(r"\\begin\{highlights\}(.*?)\\end\{highlights\}", tex, re.S)[1]
    items = re.findall(r"\\item (.+)", block)
    assert len(items) == 4
    assert all(len(item.replace(r"\%", "%").strip()) <= 85 for item in items)


def test_headline_numeric_consistency(tex):
    external = read(RUNS / "paper_external_baselines_results.json")
    v27 = read(RUNS / "unified_120_v27_results.json")
    v28 = read(RUNS / "unified_120_v28_results.json")
    aux = read(PAPER / "paper_auxiliary_metrics.json")
    forensics = read(PAPER / "paper_score_forensics_2022.json")
    model = v28["models"]["Fam2_MultiResEvenFactor3L_ClustSkip_PilNet"]
    calmar = v28["models"]["WtEns_V28_32S_ClustBlockDiag"]["cost1"]
    pilnet = v28["models"]["WtEns_V28_32S_PilNet"]["cost1"]
    fields = [
        (model["cost1"]["sharpe"], 4), (model["cost2"]["sharpe"], 4),
        (pilnet["sharpe"], 4), (calmar["sharpe"], 4), (calmar["calmar"], 3),
        (v28["models"]["WtEns_MultiResPool_40S_PilNet_BlockDiag"]["cost1"]["calmar"], 3),
        (v28["models"]["Fam2_MultiResEvenFactor3L_ClustSkip_PilNet_BlockDiag"]["cost1"]["calmar"], 3),
        (v27["models"]["Fam3_MultiResEvenFactor_ClustSkip_ClustBlockCorr"]["cost1"]["calmar"], 3),
        (v27["models"]["Fam3_MultiResEvenFactor_ClustSkip_ClustBlockCorr"]["cost1"]["alpha_sharpe_ex_spy"], 4),
        (v28["models"]["Fam1_MultiResEvenFactor_Disj8_ClustBlockCorr"]["cost1"]["alpha_sharpe_ex_spy"], 4),
        (external["models"]["Ext1_EqualWeight_120"]["newey_west_ex_spy"]["p_alpha_nw"], 4),
        (forensics["models"]["Ext7_UnconstrainedGRN_240d"]["full_us_equities"]["pos_pct"], 2),
        (forensics["models"]["Ext6_LightGBM_240d"]["bear2022_all120"]["pos_pct"], 1),
    ]
    for name in v28["pre_registered_primaries"]:
        audit = v28["dsr_audit"][name]
        for window in ("full", "2025_2026"):
            fields.append((100 * audit[window]["ex_spy"]["n_eff"]["150"]["dsr"], 1))
    for value, digits in fields:
        assert f"{value:.{digits}f}" in tex
    reference = v28["pre_registered_primaries"][0]
    assert f'{v28["dsr_audit"][reference]["full"]["days"]:,}' in tex
    assert str(v28["n_assets"]) in tex
    for start_end in aux["oos_dates"]:
        assert start_end in tex
    for probe in forensics["sign_flip_equivariance_probe"].values():
        for value in probe.values():
            assert f"{value:.2e}" in tex


def test_four_tables_match_both_formats(tex, builder):
    tables = builder.paper_tables()
    assert builder.synchronize(tex, tables) == tex
    tab4 = {row[0]: row for row in tables[4][1:]}
    assert tab4["Ext7 GRN"][-2:] == ("1.19e+00", "7.41e-01")
    assert tab4["V28 F2"][-2:] == ("0.00e+00", "0.00e+00")
    document = Document(PREVIEW)
    assert len(document.tables) == 4
    for index, table in enumerate(document.tables, 1):
        values = [tuple(cell.text for cell in row.cells) for row in table.rows]
        assert values == tables[index], f"Word table {index}"
        assert table.rows[0]._tr.xpath("./w:trPr/w:tblHeader")


def test_word_archive_complete_and_free_of_commands(tex, builder):
    assert AI_DECLARATION_TEX.search(tex), "Elsevier generative-AI declaration missing"
    assert not INVALID_TEXT.search(strip_ai_declaration_tex(tex))
    assert "pre-registered primary" not in tex.lower() and "registered primary" not in tex.lower()
    document = Document(PREVIEW)
    assert len(document.inline_shapes) == 6
    assert sum(bool(p.text.strip()) for p in document.paragraphs) >= 50
    expected = builder.Preview(tex, builder.paper_tables())
    expected.write()
    assert [p.text for p in document.paragraphs] == [p.text for p in expected.doc.paragraphs]
    with ZipFile(PREVIEW) as package:
        assert package.testzip() is None
        media = [entry for entry in package.namelist() if entry.startswith("word/media/image")]
        assert len(media) == 6
        embedded_hashes = {hashlib.sha256(package.read(entry)).hexdigest() for entry in media}
        assert embedded_hashes == {sha256(path) for path in FIGURES.glob("*.png")}
        for name in package.namelist():
            if name.endswith((".xml", ".rels")):
                root = etree.fromstring(package.read(name))
                visible_text = strip_ai_declaration_text("\n".join(root.itertext()))
                assert not INVALID_TEXT.search(visible_text), name
                assert not re.search(r"\\[A-Za-z]+|\\[\[\](){}]", visible_text), name
    prose = "\n".join(p.text for p in document.paragraphs)
    assert "⊙" in prose and "λ" in prose
    for name in ("Theorem 1", "Proposition 2", "Algorithm 1", "CRediT", "Data and code availability"):
        assert name in prose
