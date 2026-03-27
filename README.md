# CVM Petrochemical Analysis — EBITDA Driver Decomposition

## What This Is

A data pipeline and pattern discovery toolkit that analyzes public financial statements from Brazilian petrochemical companies (CVM/B3 filings) to surface hidden patterns in EBITDA drivers.

**This is not a tool demo — it's a real analysis on real data.** The findings become the core of your presentation to potential clients.

## The Thesis

Public financial data already reveals patterns that finance teams miss. Internal data reveals 10x more. This analysis proves the first claim and makes the case for the second.

## Target Companies

| Company | Ticker | Sector | Why |
|---|---|---|---|
| Braskem | BRKM5 | Petrochemical (resins, chemicals) | Largest in Americas, complex cost structure |
| Unipar | UNIP6 | Cloro-soda, PVC | Simpler business, good comparison |
| Elekeiroz | — | Specialty chemicals | Itaúsa group, niche player |
| Suzano | SUZB3 | Pulp & paper | Cross-sector comparison (also capital-intensive) |
| Gerdau | GGBR4 | Steel | Cross-sector comparison |
| Vale | VALE3 | Mining | Cross-sector comparison |

## Quick Start

### Prerequisites

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### Step 1: Download and Parse

```bash
python scripts/01_download_and_parse.py
```

This will:
- Download DFP (annual) and ITR (quarterly) files from CVM (2020–2025)
- Filter for target companies (holding duplicates excluded automatically)
- Deduplicate DFP/ITR overlapping periods (DFP takes priority)
- Build the EBITDA driver analysis table with D&A from cash flow statements
- Save everything to `data/`

Expected output: ~10–20 minutes for first run (downloading ~100 MB)

### Step 2: Pattern Discovery

```bash
python scripts/02_pattern_discovery.py
```

This will:
- Run 6 pattern detection algorithms on the structured data
- Output ~40–50 findings (noise-filtered, capped per company per pattern)
- Generate a findings report (`data/findings/pattern_discovery_report.md`)
- Save structured findings as CSV for further analysis

### Step 3: Bring Findings to Claude

Take the output files and findings back to Claude for:
- Interpretation (what do these patterns mean for a CFO?)
- Story construction (which findings are most compelling?)
- Presentation building (structure the findings deck)

## Data Source

- **CVM Open Data Portal**: https://dados.cvm.gov.br
- **DFP**: Annual financial statements (Demonstrações Financeiras Padronizadas)
- **ITR**: Quarterly financial information (Informações Trimestrais)
- **License**: ODbL (Open Database License) — free to use and share

## Data Quality

The pipeline applies several data quality fixes automatically:

| Issue | Fix |
|---|---|
| `ORDEM_EXERC` comparison rows | Filtered to `ÚLTIMO` only (current period) |
| DFP/ITR period overlap | DFP takes priority; duplicates removed |
| Holding company contamination | `SUZANO HOLDING`, `METALURGICA GERDAU` excluded |
| Scale inconsistency | `ESCALA_MOEDA` normalization (MIL → multiply ×1000) |
| Expense sign convention | COGS/SG&A stored negative in CVM; `.abs()` applied for ratios |

Quality stats written to `data/analysis/quality_stats.json` after each run.

## Data Structure (CVM Files)

Each ZIP contains CSVs with these key columns:
- `DENOM_CIA` — Company name
- `DT_REFER` — Reference date (end of period)
- `CD_CONTA` — Account code (e.g., 3.01 = Revenue, 3.02 = COGS)
- `DS_CONTA` — Account description
- `VL_CONTA` — Account value (in BRL, check `ESCALA_MOEDA`)
- `ESCALA_MOEDA` — Scale (`MIL` = thousands, `UNIDADE` = units)
- `ORDEM_EXERC` — `ÚLTIMO` = current period, `PENÚLTIMO` = prior-year comparison row

## Pattern Detection Algorithms

| # | Pattern | Data | What It Finds |
|---|---|---|---|
| 1 | Margin Trends | Annual | Sustained compression/expansion in gross or EBIT margins (>2pp/year) |
| 2 | Cost Composition Drift | Annual | Structural shifts in COGS, SG&A, or selling expenses as % of revenue (>3pp) |
| 3 | Revenue-Cost Decoupling | Annual | Periods where costs don't move proportionally with revenue (>10pp divergence) |
| 4 | Peer Comparison | Latest period | Divergence from same-sector peers (z-score for n≥3; absolute gap for n=2) |
| 5 | Anomaly Detection | Quarterly | IQR-based outliers in individual data points |
| 6 | YoY Quarter Comparison | Quarterly | Same-quarter year-over-year changes controlling for seasonality (>15pp) |

Findings are capped per company per pattern (HIGH severity kept first) and post-processed to remove YoY findings that duplicate anomaly findings for the same period.

## File Structure

```
financial-statement-analysis/
├── scripts/
│   ├── 01_download_and_parse.py    # Data pipeline
│   └── 02_pattern_discovery.py     # Analysis engine
├── tests/
│   ├── conftest.py                 # Script loader for digit-prefixed files
│   ├── test_download_and_parse.py  # 24 tests for pipeline functions
│   └── test_pattern_discovery.py  # 59 tests for pattern detection
├── requirements.txt
├── README.md
└── data/
    ├── raw/                        # Downloaded ZIPs from CVM
    ├── processed/                  # Filtered CSVs per company
    ├── analysis/                   # Structured analysis tables + quality_stats.json
    └── findings/                   # Pattern discovery report + structured CSV
```

## Running Tests

```bash
pytest tests/ -v
```

83 tests covering all pipeline functions and pattern algorithms.

## What to Look For (Domain Knowledge Guide)

As someone with petrochemical industry experience, prioritize these:

1. **Naphtha/ethylene price passthrough** — Do COGS changes lag revenue changes? This reveals pricing power (or lack thereof).

2. **Fixed vs variable cost leverage** — In quarters where revenue drops, does the cost structure compress proportionally? Capital-intensive companies with high fixed costs show this divergence clearly.

3. **SG&A creep** — Does SG&A grow as a % of revenue even when revenue grows? This is the classic "organizational bloat" pattern.

4. **Cross-company margin divergence** — Braskem and Unipar operate in overlapping markets. If their margins diverge, why? This is the question a CFO asks.

5. **Anomalous quarters** — What happened in that quarter? One-time items, impairments, or extraordinary events are often buried in footnotes that public data doesn't surface.
