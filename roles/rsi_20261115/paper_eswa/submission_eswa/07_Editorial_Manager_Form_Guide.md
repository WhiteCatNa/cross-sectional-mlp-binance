# ESWA Editorial Manager Submission Guide

- **Portal URL**: https://www.editorialmanager.com/eswa/
- **Article Type**: `Full Length Article`
- **Review Model**: Double-Anonymized (strictly separated Title Page & Blinded Manuscript)

## 1. File Upload Mapping (Initial Submission — Recommended Word Route)

| Editorial Manager Item Type | Local File in `submission_eswa/` | Blinded? |
|---|---|---|
| Cover Letter | `01_Cover_Letter.docx` | No (Editor only) |
| Title Page (with Author Details) | `02_Title_Page.docx` | No (Editor only) |
| Manuscript (without Author Details) | `03_Manuscript_Anonymized.docx` | **YES (100% scrubbed)** |
| Highlights | `04_Highlights.docx` | **YES (100% scrubbed)** |
| Declaration of Interest Statement | `05_Declaration_of_Interest.docx` | No (Editor only) |

*(Optional / Revision Stage LaTeX Route: `06_ESWA_LaTeX_Anonymized.zip` contains flat `manuscript_anonymized.tex`, `title_page.tex`, `references.bib`, and all 6 vector PDFs.)*

## 2. Copy-Paste Metadata Fields

### Full Title
```text
Odd-Symmetric Multi-Resolution Latent Factor Networks and Intra-Pillar Correlation Preconditioning for Causal Cross-Asset Portfolio Allocation
```

### Author & Affiliation
- **First Name**: `Zhiwei`
- **Last Name**: `Jiang`
- **Affiliation**: `Independent Researcher, China`
- **Corresponding Author**: `Yes`
- **Email**: `[INSERT CORRESPONDING EMAIL]`
- **ORCID**: `[OPTIONAL: 0000-0000-0000-0000]`

### Abstract
```text
Learned cross-asset allocators can absorb secular drift, amplify covariance estimation error, and appear robust when overlapping targets or repeated model selection are ignored. We combine an odd-symmetric, multi-resolution latent factor network with stress-adaptive intra-pillar correlation preconditioning. The double-purged walk-forward replay covers 120 futures, equities, exchange-traded funds and cryptocurrencies over 1,991 sessions from 2019 to 2026. An FP32 probe produces sign-flip and zero-input maximum errors of 0.00e+00. Among six classical and tabular benchmarks, the smallest Newey–West ex-SPY alpha p-value is 0.0849. The pre-specified V28 ensemble with pillar-level performance budgeting (PilNet) achieves 1.3593 Sharpe at base cost and 1.3117 at doubled cost, with ex-SPY alpha Sharpe 1.0540 and alpha p-value 0.0034. The pre-specified ensemble with intra-pillar block-diagonal preconditioning and cluster budgets (ClustBlockDiag) achieves 1.2994 Sharpe, 1.224 Calmar, a maximum drawdown of -7.90%, eight positive annual folds, and alpha p-value 0.0026. Their full-period ex-SPY deflated Sharpe probabilities at 150 effective trials are 98.8% and 99.0%. The exploratory deep dual-resolution family attains Sharpe ratios of 1.4569 and 1.4085 at the two cost levels. The unconstrained neural comparator records higher headline Sharpe in its block variant, while it and LightGBM assign positive equity scores to every eligible observation in 2022. The deep odd model assigns positive scores to 50.64% of all eligible asset-days that year, and selected odd block variants earn bear-year Sharpe ratios from 1.88 to 2.61. These frozen-universe replays provide historical descriptive evidence, with separate statistical tests and selection sensitivity analyses. Prospective verification remains necessary.
```

### Keywords (6)
```text
Cross-asset portfolio allocation; Sign-flip equivariance; Odd-symmetric neural networks; Latent factor attention; Intra-pillar covariance shrinkage; Purged walk-forward validation
```

### Highlights (4 bullets, all <= 85 chars)
- `Exact odd-symmetric neural engine achieves 0.00e+00 FP32 sign-flip equivariance.` (80 chars)
- `Pre-specified 32-seed ensemble: Sharpe 1.36 (1x), 1.31 (2x); alpha p = 0.0034.` (78 chars)
- `Intra-pillar block shrinkage lifts Calmar by 0.16 to 0.50 in seven matched pairs.` (81 chars)
- `2022: GBDT and unconstrained nets score 100% of US equities long; odd nets 66-82%.` (82 chars)

### Funding Statement
```text
This research did not receive any specific grant from funding agencies in the public, commercial, or not-for-profit sectors.
```

### Declaration of Competing Interest
```text
The author declares that there are no known competing financial interests or personal relationships that could have appeared to influence the work reported in this paper.
```

### CRediT Authorship Contribution Statement
```text
Zhiwei Jiang: Conceptualization, Methodology, Software, Validation, Formal analysis, Investigation, Data curation, Writing – original draft, Writing – review & editing, Visualization.
```

### Suggested ESWA Classifications (Select 2–4 matching items in Editorial Manager)
- `Financial engineering / Portfolio optimization`
- `Deep learning / Neural networks`
- `Time series forecasting / Financial time series`
- `Decision support systems`

### Declaration of Generative AI (paste into the Editorial Manager AI-declaration item)
```text
During the preparation of this work the author used large language model assistants (OpenAI ChatGPT and Codex, Google Gemini, and Anthropic Claude) to help write and test software, verify numerical results against the saved result ledgers, generate figures, and draft and edit the manuscript text. After using these tools, the author reviewed and edited the content as needed and takes full responsibility for the content of the published article.
```

### Data Availability (Editorial Manager data statement)
```text
The data and code supporting the findings of this study are available from the corresponding author upon reasonable request.
```

## 3. Double-Anonymization Audit Checklist (Verified Automatically)
- Zero occurrences of author name (`Zhiwei`, `Jiang`), former affiliation (`Anhui`, `Railway`), or GitHub username (`WhiteCatNa`) in `03_Manuscript_Anonymized.docx`, `04_Highlights.docx`, and `manuscript_anonymized.tex`.
- Word `docProps/core.xml` and `docProps/app.xml` author/company metadata scrubbed to empty strings.
- All 6 embedded 300 DPI PNGs and 4 tables verified intact.
