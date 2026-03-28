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
| Suzano | SUZB3 | Pulp & paper | Cross-sector comparison (also capital-intensive) |
| Gerdau | GGBR4 | Steel | Cross-sector comparison |
| Vale | VALE3 | Mining | Cross-sector comparison |

> Elekeiroz was originally targeted but has insufficient CVM filings; excluded from the active pipeline.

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
- Classify every finding with a DQ-validated anomaly type (`DATA_ISSUE`, `ACCOUNTING_EVENT`, `VALID_SIGNAL`, `EVENT_DRIVEN_BUT_PLAUSIBLE`, `LOW_CONFIDENCE_SIGNAL`)
- Build composite signals aggregating correlated findings into 8 named signal types
- Score each company 0–100 across 5 risk dimensions and assign a priority label (CRITICAL / HIGH / MEDIUM / LOW)
- Generate a findings report (`data/findings/pattern_discovery_report.md`)
- Save structured findings, composite signals, and risk scores as CSVs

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

## Data Quality and Confidence Layer

Every finding is enriched with a DQ classification before composite signals are built:

| Anomaly Type | Meaning |
|---|---|
| `DATA_ISSUE` | Non-standalone row with implausible metric value — likely a pipeline artifact |
| `ACCOUNTING_EVENT` | Standalone row with implausible value — possible one-time item or restatement |
| `VALID_SIGNAL` | Adjacent periods also anomalous — consistent structural pattern |
| `EVENT_DRIVEN_BUT_PLAUSIBLE` | Peer companies show the same pattern — likely industry-wide event |
| `LOW_CONFIDENCE_SIGNAL` | Isolated spike with no adjacent persistence or peer confirmation |

`DATA_ISSUE` findings are forced to `LOW` confidence score. `ACCOUNTING_EVENT` findings are capped at `MEDIUM`.

## Composite Signal Engine

Correlated findings per company are aggregated into named composite signals:

| Signal Type | What It Means |
|---|---|
| `STRUCTURAL_COMPETITIVENESS_ISSUE` | Sustained margin compression vs. peers |
| `NEGATIVE_OPERATING_LEVERAGE` | Costs growing faster than revenue |
| `SECTOR_CYCLE_PRESSURE` | Industry-wide margin compression |
| `COST_STRUCTURE_DETERIORATION` | COGS and SG&A drifting upward structurally |
| `PRICING_POWER_EROSION` | Revenue-cost decoupling indicating lost pass-through |
| `OPERATIONAL_VOLATILITY` | High quarter-to-quarter instability |
| `NON_RECURRING_EVENT` | Isolated anomaly confirmed by data quality layer |
| `PEER_OUTPERFORMANCE` | Margin above sector peers in latest period |

Composite confidence is DQ-adjusted: if the majority of supporting findings are `LOW` confidence, the composite is capped at `MEDIUM`.

## Risk Scoring

Each company receives a 0–100 risk score across 5 dimensions:

| Dimension | What It Captures |
|---|---|
| Magnitude | How severe are the detected patterns? |
| Persistence | How long have the patterns lasted? |
| Confirmation | Are findings corroborated across multiple patterns? |
| Peer gap | How far below sector peers in key metrics? |
| Data confidence | Penalises scores when data quality is low |

Priority labels: **CRITICAL** (≥80) · **HIGH** (≥60) · **MEDIUM** (≥35) · **LOW** (<35)

## File Structure

```
financial-statement-analysis/
├── scripts/
│   ├── 01_download_and_parse.py    # Data pipeline
│   └── 02_pattern_discovery.py     # Analysis engine
├── tests/
│   ├── conftest.py                 # Script loader for digit-prefixed files
│   ├── test_download_and_parse.py  # 24 tests for pipeline functions
│   └── test_pattern_discovery.py  # 161 tests for pattern detection, DQ, composite signals, risk scoring
├── requirements.txt
├── README.md
└── data/
    ├── raw/                        # Downloaded ZIPs from CVM
    ├── processed/                  # Filtered CSVs per company
    ├── analysis/                   # Structured analysis tables + quality_stats.json
    └── findings/
        ├── pattern_discovery_report.md   # Human-readable findings report
        ├── findings_structured.csv       # All findings with anomaly_type + confidence_reason
        ├── composite_signals.csv         # Composite signals per company
        └── company_risk_scores.csv       # Risk scores, priority labels, top drivers
```

## Running Tests

```bash
pytest tests/ -v
```

185 tests covering pipeline functions, pattern algorithms, DQ classification, composite signal engine, and risk scoring.

## What to Look For (Domain Knowledge Guide)

As someone with petrochemical industry experience, prioritize these:

1. **Naphtha/ethylene price passthrough** — Do COGS changes lag revenue changes? This reveals pricing power (or lack thereof).

2. **Fixed vs variable cost leverage** — In quarters where revenue drops, does the cost structure compress proportionally? Capital-intensive companies with high fixed costs show this divergence clearly.

3. **SG&A creep** — Does SG&A grow as a % of revenue even when revenue grows? This is the classic "organizational bloat" pattern.

4. **Cross-company margin divergence** — Braskem and Unipar operate in overlapping markets. If their margins diverge, why? This is the question a CFO asks.

5. **Anomalous quarters** — What happened in that quarter? One-time items, impairments, or extraordinary events are often buried in footnotes that public data doesn't surface.
