"""Export manuscript.tex and the checksummed research ledgers to Word."""
import argparse
import hashlib
import json
import re
import tempfile
import unicodedata
from pathlib import Path
from zipfile import ZipFile

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.style import WD_STYLE_TYPE
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent / "runs"
TEX = HERE / "manuscript.tex"
DOCX = HERE / "manuscript_eswa_preview.docx"
F26 = "Fam2_EvenFactorAttn_ClustSkip_IC18"
F27 = "Fam3_MultiResEvenFactor_ClustSkip"
F281 = "Fam1_MultiResEvenFactor_Disj8"
F282 = "Fam2_MultiResEvenFactor3L_ClustSkip"
RIDGE = "Ext5_Ridge_240d"
LGB = "Ext6_LightGBM_240d"
GRN = "Ext7_UnconstrainedGRN_240d"
PIL = "_PilNet"
BD = "_PilNet_BlockDiag"
CBC = "_ClustBlockCorr"
CBD = "_ClustBlockDiag"
EMA = "_EMA045"
NAVY = "183153"
CITE = re.compile(r"\\cite(p|t|alp|alt)?\{([^{}]+)\}")
TABLE_DATA = re.compile(r"^% TABLE-DATA (\d) BEGIN\n.*?^% TABLE-DATA \1 END$", re.M | re.S)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def fmt(value, digits):
    return "—" if value is None else f"{value:.{digits}f}".replace("-", "−")


def positive(values):
    return f"{sum(value > 0 for value in values)}/{len(values)}"


def paper_tables():
    aux = read(HERE / "paper_auxiliary_metrics.json")
    for name, sha in aux["result_sources_sha256"].items():
        if hashlib.sha256((RUNS / name).read_bytes()).hexdigest() != sha:
            raise ValueError(f"Changed result ledger: {name}")
    external = read(RUNS / "paper_external_baselines_results.json")
    versions = {v: read(RUNS / f"unified_120_v{v}_results.json") for v in (24, 26, 27, 28)}
    models = external["models"].copy()
    for version in versions.values():
        models.update(version["models"])
    history = read(RUNS / "multi_asset_flagship_summary.json")
    ladder = {row["stage"]: row for row in history["evolution"]}
    forensics = read(HERE / "paper_score_forensics_2022.json")
    benchmarks = [("Portfolio", "1× SR", "2× SR", "aSR", "t", "p", "Calmar", "MDD %", "SPY β",
                   "Bear SR", "+ pillars", "+ years")]
    for label, key in (
        ("Ext1 Equal weight", "Ext1_EqualWeight_120"),
        ("Ext2 Risk parity", "Ext2_RiskParity_120"),
        ("Ext3 TSMOM", "Ext3_TSMOM_MOP2012" + EMA),
        ("Ext4 CSMOM", "Ext4_CSMOM_AMP2013" + EMA),
        ("Ext5 Ridge", RIDGE + EMA),
        ("Ext6 LightGBM", LGB + EMA),
        ("Ext7 GRN, PilNet", GRN + PIL),
        ("Ext7 GRN, BD", GRN + BD),
        ("V28 32S, PilNet", "WtEns_V28_32S" + PIL),
        ("V28 32S, CBD", "WtEns_V28_32S" + CBD),
        ("V28 40S, hybrid", "WtEns_MultiResPool_40S_Hyb6040_PilNet_ClustBlkDiag"),
        ("V27 F3, CBC", F27 + CBC),
        ("V28 F2, PilNet", F282 + PIL),
        ("V28 F2, BD", F282 + BD),
    ):
        row = models[key]
        cost = row["cost1"]
        nw = row.get("newey_west_ex_spy") or external["newey_west_ex_spy_references"].get(key)
        t = fmt(nw["t_alpha_nw"], 2) if nw else fmt(cost["alpha_tstat_ex_spy"], 2) + "†"
        p = fmt(nw["p_alpha_nw"], 4) if nw else "—"
        benchmarks.append((label, fmt(cost["sharpe"], 4), fmt(row["cost2"]["sharpe"], 4),
                           fmt(cost["alpha_sharpe_ex_spy"], 4), t, p, fmt(cost["calmar"], 3),
                           fmt(cost["mdd_pct"], 2), fmt(cost["beta_spy"], 3),
                           fmt(bear_sharpe(row), 2),
                           positive([x["tot_ret_pct"] for x in row["class_attr"].values()]),
                           positive([x["ret_pct"] for x in cost["yearly_sharpe"].values()])))

    milestones = [("Milestone", "Assets", "1× SR", "2× SR", "aSR", "Calmar", "MDD %")]

    def milestone(label, n, sr1, sr2, alpha, calmar, mdd):
        milestones.append((label, str(n), fmt(sr1, 4), fmt(sr2, 4), fmt(alpha, 4),
                           fmt(calmar, 3), fmt(mdd, 2)))

    for label, stage in (
        ("V2 Structural rule", "V2_Struct"), ("V3 Unconstrained", "V3_Biased"),
        ("V4 Odd symmetry", "V4_OddSym"), ("V8 Cluster mixing", "V8_ClustMix"),
        ("V9 FiLM", "V9_FiLM"), ("V13 Tri-statistic MoE", "V13_TriStatMoE"),
        ("V23 Elite 120S, PilAdp", "V23_Elite15_120S_PilAdp"),
        ("V24 ClustSkip, CBC", "V24_ClustSkip_ClustBlkCorr"),
        ("V25 RiskCost, PilNet", "V25_Fam1_RiskCost_PilNet"),
        ("V26 F2, PilNet", "V26_EvenFactor_ClustSkip_PilNet"),
        ("V27 F3, CBC", "V27_MultiResEvenFactor_ClustBlkCorr"),
        ("V28 F2, PilNet", "V28_MultiRes3L_PilNet"),
        ("V28 F2, BD", "V28_MultiRes3L_PilNet_BlkDiag"),
    ):
        row = ladder[stage]
        milestone(label, *[row[field] for field in ("n_assets", "sharpe_1x", "sharpe_2x",
                                                    "alpha_sharpe_ex_spy", "calmar", "mdd_pct")])
    for label, key in (("V28 F1, CBC (replication)", F281 + CBC),
                       ("V28 F3, PilNet (three streams)", "Fam3_TriResEvenFactor_ClustSkip" + PIL),
                       ("V28 F4, EBHier PilNet", "Fam4_MultiResEvenFactor_IC20_RegDrop_EBHier_PilNet")):
        row = models[key]
        cost = row["cost1"]
        milestone(label, versions[28]["n_assets"], cost["sharpe"], row["cost2"]["sharpe"],
                  cost["alpha_sharpe_ex_spy"], cost["calmar"], cost["mdd_pct"])

    audit = [("Pre-specified slot", "Full total (%)", "Full ex-SPY (%)", "Late ex-SPY (%)")]
    for number in (26, 27, 28):
        version = versions[number]
        for slot, key in zip(("SR", "Calmar"), version["pre_registered_primaries"], strict=True):
            data = version["dsr_audit"][key]
            groups = []
            for window, series in (("full", "total"), ("full", "ex_spy"), ("2025_2026", "ex_spy")):
                trials = data[window][series]["n_eff"]
                groups.append(" / ".join(fmt(100 * trials[n]["dsr"], 1) for n in ("50", "150", "300")))
            variant = {"PilNet": "PilNet", "BlockCorr": "BC", "ClustBlockDiag": "CBD"}[key.rsplit("_", 1)[1]]
            audit.append((f"V{number} {slot}, {variant}", *groups))

    scores = [("Score model", "Full US %", "Bear US %", "Bear crypto %", "Bear all %",
               "Base SR", "Block SR", "Flip error", "Zero norm")]
    for label, key, base, block in (
        ("Ext5 Ridge", RIDGE, RIDGE + EMA, None),
        ("Ext6 LightGBM", LGB, LGB + EMA, LGB + CBD),
        ("Ext7 GRN", GRN, GRN + PIL, GRN + BD),
        ("V24 F4", "V24_Fam4", "Fam4_TokRegDual_ClustSkip_IC12_PilAdp",
         "Fam4_TokRegDual_ClustSkip_IC12" + CBC),
        ("V26 F2", "V26_Fam2", F26 + PIL, F26 + "_PilNet_BlockCorr"),
        ("V27 F3", "V27_Fam3", F27 + PIL, F27 + CBC),
        ("V28 F1", "V28_Fam1", F281 + PIL, F281 + CBC),
        ("V28 F2", "V28_Fam2", F282 + PIL, F282 + BD),
    ):
        row = forensics["models"][key]
        fields = ("full_us_equities", "bear2022_us_equities", "bear2022_crypto_majors", "bear2022_all120")
        percentages = [fmt(row[field]["pos_pct"], 2) for field in fields]
        probe_key = f"V28_{F282}" if key == "V28_Fam2" else key
        probe = forensics["sign_flip_equivariance_probe"].get(probe_key)
        errors = ([f"{probe[f]:.2e}" for f in ("odd_sym_max_abs_err", "zero_odd_max_abs_out")]
                  if probe else ["—", "—"])
        bear = [fmt(bear_sharpe(models[k]), 2) if k else "—" for k in (base, block)]
        scores.append((label, *percentages, *bear, *errors))
    return {1: benchmarks, 2: milestones, 3: audit, 4: scores}


def bear_sharpe(row):
    return row["cost1"]["subwindows"]["2022_Bear"]["sharpe"]


def latex_cell(value):
    return (value.replace("×", r"$\times$").replace("β", r"$\beta$").replace("−", "-")
            .replace("%", r"\%").replace("†", r"$^{\dagger}$").replace("—", "---"))


def synchronize(tex, tables):
    def block(match):
        number = int(match[1])
        header, *rows = tables[number]
        layout = "l" + "r" * (len(header) - 1)
        cells = lambda row: " & ".join(map(latex_cell, row)) + r" \\"
        return "\n".join((f"% TABLE-DATA {number} BEGIN", f"\\begin{{tabular}}{{{layout}}}",
                          r"\toprule", cells(header), r"\midrule", *map(cells, rows),
                          r"\bottomrule", r"\end{tabular}", f"% TABLE-DATA {number} END"))

    if sorted(int(match[1]) for match in TABLE_DATA.finditer(tex)) != sorted(tables):
        raise ValueError("Expected one LaTeX data block per table")
    return TABLE_DATA.sub(block, tex)


def unicode_latex(text):
    accents = {"'": "\u0301", '"': "\u0308", "^": "\u0302", "v": "\u030c",
               "c": "\u0327", "~": "\u0303", "`": "\u0300"}
    text = re.sub(r"""\\(['"^vc~`])\s*\{?([A-Za-z])\}?""",
                  lambda m: unicodedata.normalize("NFC", m[2] + accents[m[1]]), text)
    replacements = {r"\dots": "…", r"\ss": "ß", r"\i": "ı", r"\L": "Ł", r"\&": "&", r"\%": "%",
                    r"\_": "_", r"\$": "$", "---": "—", "--": "–", "~": " "}
    for token, replacement in replacements.items():
        text = text.replace(token, replacement)
    return text.replace("{", "").replace("}", "")


def bibliography():
    entries = re.findall(r"^@\w+\{([^,]+),\s*\n(.*?)^\}", (HERE / "references.bib").read_text(), re.M | re.S)
    fields = re.compile(r"^\s*(\w+)\s*=\s*\{(.*)\},?\s*$", re.M)
    return {key: {field: unicode_latex(value) for field, value in fields.findall(body)}
            for key, body in entries}


def author_names(record):
    return record["author"].split(" and ")


def surnames(record):
    return [name.split(",")[0] for name in author_names(record)]


def harvard(record):
    authors = ", ".join(author_names(record))
    if "institution" in record and "journal" not in record:
        report = " ".join(part for part in (record.get("type", "Working Paper"), record.get("number", "")) if part)
        details = ", ".join(part for part in (report, record["institution"]) if part)
    else:
        publication = record.get("journal") or record.get("booktitle") or record["publisher"]
        if "address" in record and "journal" not in record and "booktitle" not in record:
            publication = f"{record['address']}: {publication}"
        volume = record.get("volume", "")
        if "number" in record:
            volume += f"({record['number']})"
        details = ", ".join(part for part in (publication, volume, record.get("pages")) if part)
    doi = f" https://doi.org/{record['doi']}" if "doi" in record else ""
    return f"{authors} ({record['year']}). {record['title'].rstrip('.')}. {details}.{doi}"


class Preview:
    def __init__(self, tex, tables):
        self.tex = tex
        self.tables = tables
        self.refs = bibliography()
        self.doc = Document()
        self.section = self.subsection = 0
        self.configure()

    def configure(self):
        section = self.doc.sections[0]
        section.page_width, section.page_height = Inches(8.5), Inches(11)
        section.left_margin = section.right_margin = Inches(.72)
        section.top_margin = section.bottom_margin = Inches(.78)
        for style in self.doc.styles:
            if style.type == WD_STYLE_TYPE.PARAGRAPH:
                style.font.name = "Times New Roman"
        normal = self.doc.styles["Normal"]
        normal.font.size = Pt(11.5)
        normal.paragraph_format.line_spacing = 1.15
        normal.paragraph_format.space_after = Pt(6)
        for name, size in (("Title", 19), ("Heading 1", 15), ("Heading 2", 12), ("Heading 3", 11)):
            self.doc.styles[name].font.size = Pt(size)
            self.doc.styles[name].font.color.rgb = RGBColor.from_string(NAVY)
        for name, size in (("Exhibit Caption", 9.4), ("Table Text", 8.3), ("Statement", 11),
                           ("Equation", 10.5), ("Harvard Reference", 10)):
            style = self.doc.styles.add_style(name, WD_STYLE_TYPE.PARAGRAPH)
            style.base_style = normal
            style.font.size = Pt(size)
            style.paragraph_format.keep_together = True
        ref = self.doc.styles["Harvard Reference"].paragraph_format
        ref.left_indent, ref.first_line_indent = Inches(.25), Inches(-.25)
        equation = self.doc.styles["Equation"]
        equation.font.name = "Cambria Math"
        equation.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
        footer = section.footer.paragraphs[0]
        footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
        page = OxmlElement("w:fldSimple")
        page.set(qn("w:instr"), "PAGE")
        footer._p.append(page)

    def plain(self, tex):
        def cite(match):
            mode, keys = match.groups()
            citations = []
            for key in keys.split(","):
                record = self.refs[key.strip()]
                names = surnames(record)
                author = " and ".join(names) if len(names) <= 2 else names[0] + " et al."
                year = record["year"]
                citations.append(f"{author} ({year})" if mode in ("t", "alt") else f"{author}, {year}")
            text = "; ".join(citations)
            return f"({text})" if mode in (None, "p") else text

        tex = CITE.sub(cite, tex)
        tex = re.sub(r"\\ref\{(?:fig|tab):(\d)\}", r"\1", tex)
        for label, number in (("alg:pipeline", 1), ("thm:odd", 1), ("prop:routing", 2)):
            tex = tex.replace(r"\ref{" + label + "}", str(number))
        def inline_math(match):
            expr = match[1].strip()
            expr = expr.replace(r"\mathcal{R}", "ℛ").replace(r"\mathcal R", "ℛ")
            expr = expr.replace("X_o", "Xₒ").replace("X_e", "Xₑ")
            return expr

        tex = re.sub(r"(?<!\\)\$([^$]+)\$", inline_math, tex)
        tex = re.sub(r"\\(?:emph|texttt|textbf)\{([^{}]*)\}", r"\1", tex)
        if re.search(r"\\(?![&%_$])|(?<!\\)[{}$]", tex):
            raise ValueError(f"Unhandled LaTeX in Word source: {tex[:180]}")
        return " ".join(unicode_latex(tex).split())

    def caption(self, text, keep_next=False):
        p = self.doc.add_paragraph(self.plain(text), "Exhibit Caption")
        p.paragraph_format.keep_with_next = keep_next

    def table(self, number, segment):
        data = self.tables[number]
        caption = re.search(r"(?m)^\\caption\{(.+)\}$", segment)[1]
        self.caption(f"Table {number}. {caption}", keep_next=True)
        table = self.doc.add_table(rows=0, cols=len(data[0]))
        table.autofit = False
        widths = {
            1: (2.15, .95, .95, .95, .75, .92, 1.12, 1.05, .92, .95, .92, .82),
            2: (3.75, .8, 1, 1, 1, 1, 1),
            3: (1.65, 1.45, 1.45, 1.45),
            4: (1.58, 1.02, 1.02, 1.32, 1.0, .86, .86, 1.0, 1.0),
        }[number]
        sizes = [Inches(7.06 * width / sum(widths)) for width in widths]
        for col, width in zip(table.columns, sizes, strict=True):
            col.width = width
        for index, values in enumerate(data):
            row = table.add_row()
            props = row._tr.get_or_add_trPr()
            props.append(OxmlElement("w:cantSplit"))
            if index == 0:
                props.append(OxmlElement("w:tblHeader"))
            for col, (cell, value, width) in enumerate(zip(row.cells, values, sizes, strict=True)):
                cell.width = width
                p = cell.paragraphs[0]
                p.style = "Table Text"
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT if col == 0 else WD_ALIGN_PARAGRAPH.RIGHT
                p.paragraph_format.space_after = p.paragraph_format.space_before = Pt(3)
                p.paragraph_format.keep_with_next = index == 0
                p.add_run(value).bold = index == 0
                if index in (0, len(data) - 1):
                    borders = OxmlElement("w:tcBorders")
                    for side in (("top", "bottom") if index == 0 else ("bottom",)):
                        border = OxmlElement(f"w:{side}")
                        for attr, setting in (("val", "single"), ("sz", "6"), ("color", NAVY)):
                            border.set(qn(f"w:{attr}"), setting)
                        borders.append(border)
                    cell._tc.get_or_add_tcPr().append(borders)
        note = re.search(r"(?m)^\\paperNote\{(.+)\}$", segment)
        if note:
            self.caption(note[1])

    def figure(self, segment):
        path = re.search(r"\\includegraphics\[[^\]]+\]\{([^{}]+)\}", segment)[1]
        number = re.search(r"fig(\d)_", path)[1]
        caption = re.search(r"(?m)^\\caption\{(.+)\}$", segment)[1]
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.keep_with_next = True
        p.add_run().add_picture(str((HERE / path).with_suffix(".png")), width=Inches(7.06))
        self.caption(f"Fig. {number}. {caption}")

    def statement(self, title, paragraphs, bullet=False):
        heading = self.doc.add_paragraph(title, "Heading 3")
        shade = OxmlElement("w:shd")
        shade.set(qn("w:fill"), "E9EFF6")
        heading._p.get_or_add_pPr().append(shade)
        for index, paragraph in enumerate(paragraphs):
            p = self.doc.add_paragraph(paragraph, "List Bullet" if bullet else "Statement")
            p.paragraph_format.left_indent = Inches(.22)
            p.paragraph_format.keep_with_next = index < len(paragraphs) - 1

    def heading(self, line):
        title = self.plain(re.search(r"\{(.+)\}", line)[1])
        if line.startswith(r"\subsection"):
            self.subsection += 1
            self.doc.add_heading(f"{self.section}.{self.subsection}  {title}", 2)
        elif line.startswith(r"\section*"):
            self.doc.add_heading(title, 1)
        else:
            self.section += 1
            self.subsection = 0
            self.doc.add_heading(f"{self.section}  {title}", 1)

    def write(self):
        metadata = lambda tag: re.search(rf"(?m)^\\{tag}\{{(.+)\}}$", self.tex)[1]
        title = metadata("title")
        author = metadata("author").removesuffix(r"\corref{cor}")
        self.doc.core_properties.title = title
        self.doc.core_properties.author = author
        self.doc.core_properties.subject = "Expert Systems with Applications manuscript preview"
        self.doc.add_heading(title, 0)
        self.doc.add_paragraph(author)
        self.doc.add_paragraph(metadata("address"))
        self.doc.add_paragraph("Corresponding author.", "Exhibit Caption")
        self.doc.add_heading("Abstract", 1)
        self.doc.add_paragraph(self.plain(re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", self.tex, re.S)[1]))
        highlights = re.search(r"\\begin\{highlights\}(.*?)\\end\{highlights\}", self.tex, re.S)[1]
        self.statement("Highlights", [self.plain(item) for item in re.findall(r"\\item (.+)", highlights)], bullet=True)
        keywords = re.search(r"\\begin\{keyword\}(.*?)\\end\{keyword\}", self.tex, re.S)[1]
        self.doc.add_paragraph("Keywords\n" + ", ".join(map(self.plain, keywords.split(r"\sep"))))
        body = self.tex.split(r"\end{frontmatter}", 1)[1].split(r"\bibliographystyle", 1)[0]
        blocks = re.compile(
            r"(% WORD-EQUATION: [^\n]+\n\\\[.*?\\\]|"
            r"\\begin\{(?P<kind>figure|table|theorem|proposition|algorithm|enumerate)\}.*?\\end\{(?P=kind)\}|"
            r"(?m:^\\(?:section\*?|subsection)\{[^\n]+\}$))", re.S)
        position = 0
        for match in blocks.finditer(body):
            self.prose(body[position:match.start()])
            self.block(match[0], match["kind"])
            position = match.end()
        self.prose(body[position:])
        self.doc.add_heading("References", 1)
        cited = {key.strip() for _, keys in CITE.findall(self.tex) for key in keys.split(",")}
        order = lambda key: (surnames(self.refs[key])[0].casefold(), self.refs[key]["year"], key)
        for key in sorted(cited, key=order):
            self.doc.add_paragraph(harvard(self.refs[key]), "Harvard Reference")

    def prose(self, tex):
        for paragraph in re.split(r"\n\s*\n", tex.strip()):
            if paragraph:
                self.doc.add_paragraph(self.plain(paragraph))

    def block(self, text, kind):
        if text.startswith("% WORD-EQUATION: "):
            self.doc.add_paragraph(text.splitlines()[0].removeprefix("% WORD-EQUATION: "), "Equation")
        elif kind == "figure":
            self.figure(text)
        elif kind == "table":
            self.table(int(re.search(r"\\label\{tab:(\d)\}", text)[1]), text)
        elif kind in ("theorem", "proposition"):
            number = {"theorem": 1, "proposition": 2}[kind]
            title = re.match(r"\\begin\{\w+\}\[(.+)\]", text)[1]
            content = re.sub(r"\\label\{[^}]+\}", "", "\n".join(text.splitlines()[1:-1])).strip()
            self.statement(f"{kind.capitalize()} {number}. {self.plain(title)}",
                           [self.plain(p) for p in re.split(r"\n\s*\n", content)])
        elif kind == "algorithm":
            title = re.search(r"\\caption\{(.+)\}", text)[1]
            steps = re.findall(r"(?m)^\\STATE (.+)$", text)
            self.statement("Algorithm 1. " + self.plain(title),
                           [f"{i}. {self.plain(step)}" for i, step in enumerate(steps, 1)])
        elif kind == "enumerate":
            for item in re.findall(r"(?m)^\\item (.+)$", text):
                self.doc.add_paragraph(self.plain(item), "List Number")
        else:
            self.heading(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sync-tables", action="store_true", help="Refresh the marked LaTeX table bodies")
    args = parser.parse_args()
    tex = TEX.read_text(encoding="utf-8")
    tables = paper_tables()
    canonical = synchronize(tex, tables)
    if args.sync_tables:
        TEX.write_text(canonical, encoding="utf-8")
    elif canonical != tex:
        raise SystemExit("LaTeX tables differ from the frozen ledgers. Run with --sync-tables.")
    preview = Preview(canonical, tables)
    preview.write()
    with tempfile.TemporaryDirectory(dir=HERE) as temp:
        path = Path(temp) / DOCX.name
        preview.doc.save(path)
        with ZipFile(path) as package:
            if package.testzip() is not None:
                raise ValueError("Preview ZIP failed CRC validation")
        check = Document(path)
        if len(check.tables) != 4 or len(check.inline_shapes) != 6:
            raise ValueError("Preview must contain four tables and six figures")
        path.replace(DOCX)
    print(DOCX)


if __name__ == "__main__":
    main()
