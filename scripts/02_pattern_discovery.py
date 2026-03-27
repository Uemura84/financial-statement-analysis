"""
Pattern Discovery — EBITDA Driver Decomposition
=================================================
Analyzes structured financial data to surface hidden patterns
that finance teams typically miss. This is the core methodology
for the "Discover" layer.

Patterns we look for:
1. Margin compression/expansion trends (annual data)
2. Cost composition drift (annual data)
3. Revenue-cost decoupling (annual data)
4. Cross-company divergence within the same sector
5. Anomalous quarters (statistical outliers, quarterly data)
6. YoY same-quarter comparison to control for seasonality

Usage:
    python 02_pattern_discovery.py

Requires: output from 01_download_and_parse.py
"""

import json
import pandas as pd
import numpy as np
from collections import defaultdict
from pathlib import Path
from datetime import datetime

ANALYSIS_DIR = Path("data/analysis")
PROCESSED_DIR = Path("data/processed")
OUTPUT_DIR = Path("data/findings")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Sector map for peer comparison — only companies in the same sector are compared.
# Keys are uppercase name fragments matching DENOM_CIA values.
SECTOR_MAP = {
    "BRASKEM":   "Petrochemical",
    "UNIPAR":    "Petrochemical",
    "ELEKEIROZ": "Petrochemical",
    "SUZANO":    "Pulp & Paper",
    "GERDAU":    "Steel",
    "VALE":      "Mining",
}


# =============================================================================
# Pattern 1: Margin Trend Analysis
# =============================================================================

def analyze_margin_trends(df: pd.DataFrame, periods_per_year: int = 4) -> list:
    """
    Detect sustained margin compression or expansion.

    A CFO cares about this because:
    - Gradual margin erosion often goes unnoticed period by period
    - The rate of change matters more than the absolute level
    - Divergence from sector peers signals company-specific issues

    Args:
        periods_per_year: 4 for quarterly data, 1 for annual data.
                          Used to annualize the slope for reporting.
    """
    findings = []

    for company in df['DENOM_CIA'].unique():
        comp = df[df['DENOM_CIA'] == company].sort_values('DT_REFER').copy()

        if len(comp) < 4:  # Need at least 4 periods for trend analysis
            continue

        for margin_col in ['Gross_Margin_pct', 'EBIT_Margin_pct']:
            if margin_col not in comp.columns:
                continue

            series = comp[margin_col].dropna()
            if len(series) < 4:
                continue

            # Linear trend
            x = np.arange(len(series))
            slope, intercept = np.polyfit(x, series.values, 1)

            # Annualized rate of change
            annual_change = slope * periods_per_year

            # Volatility (standard deviation)
            volatility = series.std()

            # Recent vs historical average
            recent_avg = series.tail(4).mean()
            historical_avg = series.mean()

            # Flag significant trends
            if abs(annual_change) > 2:  # More than 2pp per year
                direction = "compression" if annual_change < 0 else "expansion"
                findings.append({
                    'company': company,
                    'metric': margin_col,
                    'pattern': f'Margin {direction}',
                    'annual_change_pp': round(annual_change, 2),
                    'current_level': round(series.iloc[-1], 2),
                    'volatility': round(volatility, 2),
                    'periods_analyzed': len(series),
                    'severity': 'HIGH' if abs(annual_change) > 5 else 'MEDIUM',
                    'insight': (
                        f"{company}: {margin_col.replace('_pct', '')} shows "
                        f"{direction} of {abs(annual_change):.1f}pp/year. "
                        f"Current: {series.iloc[-1]:.1f}%, "
                        f"Historical avg: {historical_avg:.1f}%. "
                        f"{'This rate is unsustainable and warrants investigation.' if abs(annual_change) > 5 else 'Monitor closely.'}"
                    )
                })

            # Flag high volatility
            if volatility > 5:
                findings.append({
                    'company': company,
                    'metric': margin_col,
                    'pattern': 'High margin volatility',
                    'volatility': round(volatility, 2),
                    'min': round(series.min(), 2),
                    'max': round(series.max(), 2),
                    'range': round(series.max() - series.min(), 2),
                    'severity': 'MEDIUM',
                    'insight': (
                        f"{company}: {margin_col.replace('_pct', '')} swings "
                        f"from {series.min():.1f}% to {series.max():.1f}% "
                        f"(range: {series.max() - series.min():.1f}pp). "
                        f"High volatility suggests exposure to commodity cycles "
                        f"or pricing power issues."
                    )
                })

    return findings


# =============================================================================
# Pattern 2: Cost Composition Drift
# =============================================================================

def analyze_cost_drift(df: pd.DataFrame) -> list:
    """
    Detect changes in cost structure that aren't explained by revenue changes.

    This is the classic "hidden pattern" — costs can shift between categories
    (e.g., COGS absorbing costs that used to be in SG&A, or vice versa)
    without anyone noticing because the total looks stable.
    """
    findings = []

    cost_cols = [
        ('COGS_pct_Revenue', 'COGS'),
        ('SGA_pct_Revenue', 'SG&A'),
        ('Selling_pct_Revenue', 'Selling Expenses'),
    ]

    for company in df['DENOM_CIA'].unique():
        comp = df[df['DENOM_CIA'] == company].sort_values('DT_REFER').copy()

        if len(comp) < 4:
            continue

        # Check if cost composition is shifting
        available_costs = [(col, name) for col, name in cost_cols if col in comp.columns]

        for col, name in available_costs:
            series = comp[col].dropna()
            if len(series) < 4:
                continue

            # Compare first half vs second half of the time series
            mid = len(series) // 2
            first_half = series.iloc[:mid].mean()
            second_half = series.iloc[mid:].mean()
            shift = second_half - first_half

            if abs(shift) > 3:  # More than 3pp shift
                econ_label = "deterioration" if shift > 0 else "improvement"
                findings.append({
                    'company': company,
                    'metric': col,
                    'pattern': 'Cost composition drift',
                    'first_half_avg': round(first_half, 2),
                    'second_half_avg': round(second_half, 2),
                    'shift_pp': round(shift, 2),
                    'severity': 'HIGH' if abs(shift) > 5 else 'MEDIUM',
                    'insight': (
                        f"{company}: {name} burden shifted from {first_half:.1f}% to "
                        f"{second_half:.1f}% of revenue — a {abs(shift):.1f}pp {econ_label}. "
                        f"This structural shift may indicate changes in "
                        f"{'input costs, product mix, or operational efficiency' if name == 'COGS' else 'organizational structure or cost allocation methodology'}."
                    )
                })

        # Check for cost transfer between categories
        # (One goes up while another goes down = potential reclassification)
        if len(available_costs) >= 2:
            for i, (col1, name1) in enumerate(available_costs):
                for col2, name2 in available_costs[i+1:]:
                    s1 = comp[col1].dropna()
                    s2 = comp[col2].dropna()

                    if len(s1) < 4 or len(s2) < 4:
                        continue

                    # Check correlation — negative correlation suggests transfer
                    if len(s1) == len(s2):
                        corr = s1.corr(s2)
                        if corr < -0.5:
                            findings.append({
                                'company': company,
                                'pattern': 'Potential cost reclassification',
                                'categories': f"{name1} ↔ {name2}",
                                'correlation': round(corr, 3),
                                'severity': 'HIGH',
                                'insight': (
                                    f"{company}: {name1} and {name2} show strong "
                                    f"negative correlation ({corr:.2f}), suggesting "
                                    f"costs may be shifting between categories. "
                                    f"This could indicate accounting reclassification "
                                    f"or genuine operational changes worth investigating."
                                )
                            })

    return findings


# =============================================================================
# Pattern 3: Revenue-Cost Decoupling
# =============================================================================

def analyze_revenue_cost_decoupling(df: pd.DataFrame) -> list:
    """
    Detect periods where costs don't move proportionally with revenue.

    In capital-intensive industries, you'd expect COGS to have a strong
    relationship with revenue. When they decouple, it signals either:
    - Fixed cost leverage (good) or de-leverage (bad)
    - Product mix changes
    - Input cost shocks being absorbed
    - Pricing power (or loss thereof)
    """
    findings = []

    revenue_col = 'Receita de Venda de Bens e/ou Serviços'
    cogs_col = 'Custo dos Bens e/ou Serviços Vendidos'

    if revenue_col not in df.columns or cogs_col not in df.columns:
        return findings

    for company in df['DENOM_CIA'].unique():
        comp = df[df['DENOM_CIA'] == company].sort_values('DT_REFER').copy()

        if len(comp) < 4:
            continue

        revenue = comp[revenue_col].dropna()
        cogs = comp[cogs_col].dropna().abs()  # COGS is typically negative

        if len(revenue) < 4 or len(cogs) < 4:
            continue

        # Compute period-over-period changes
        rev_pct_change = revenue.pct_change().dropna()
        cogs_pct_change = cogs.pct_change().dropna()

        # Find periods where revenue and COGS diverge significantly
        if len(rev_pct_change) == len(cogs_pct_change):
            delta = (cogs_pct_change.values - rev_pct_change.values) * 100

            # Flag periods with >10pp divergence
            anomalous_periods = np.where(np.abs(delta) > 10)[0]

            if len(anomalous_periods) > 0:
                for idx in anomalous_periods:
                    period_idx = rev_pct_change.index[idx]
                    date = comp.loc[period_idx, 'DT_REFER'] if period_idx in comp.index else 'Unknown'
                    rev_chg = rev_pct_change.iloc[idx] * 100
                    cogs_chg = cogs_pct_change.iloc[idx] * 100

                    findings.append({
                        'company': company,
                        'pattern': 'Revenue-cost decoupling',
                        'period': str(date),
                        'revenue_change_pct': round(rev_chg, 1),
                        'cogs_change_pct': round(cogs_chg, 1),
                        'divergence_pp': round(delta[idx], 1),
                        'severity': 'HIGH' if abs(delta[idx]) > 20 else 'MEDIUM',
                        'insight': (
                            f"{company} ({date}): Revenue changed {rev_chg:+.1f}% "
                            f"but COGS changed {cogs_chg:+.1f}% — "
                            f"a {abs(delta[idx]):.1f}pp divergence. "
                            f"{'COGS grew faster than revenue (margin pressure)' if delta[idx] > 0 else 'Revenue outpaced COGS (margin expansion)'}. "
                            f"Investigate: product mix shift, input cost changes, "
                            f"or one-time items."
                        )
                    })

    return findings


# =============================================================================
# Pattern 4: Cross-Company Comparison (sector-aware)
# =============================================================================

def analyze_peer_comparison(df: pd.DataFrame, sector_map: dict = None) -> list:
    """
    Compare financial metrics across companies in the same sector.

    Divergence from peers is one of the most powerful signals because
    it controls for macro factors (commodity prices, FX, demand cycles)
    and isolates company-specific performance.

    Args:
        sector_map: Dict mapping uppercase DENOM_CIA fragments to sector names.
                    When provided, companies are only compared within their sector.
                    When None, all companies are compared together (original behavior).
    """
    findings = []

    metric_cols = ['Gross_Margin_pct', 'EBIT_Margin_pct', 'COGS_pct_Revenue', 'SGA_pct_Revenue']
    available_metrics = [col for col in metric_cols if col in df.columns]

    if not available_metrics or df['DENOM_CIA'].nunique() < 2:
        return findings

    # Get latest period for each company
    latest = df.sort_values('DT_REFER').groupby('DENOM_CIA').tail(1).copy()

    # Assign sector labels
    def _get_sector(company_name: str) -> str:
        if sector_map:
            for fragment, sector in sector_map.items():
                if fragment.upper() in company_name.upper():
                    return sector
        return 'All'

    latest['_sector'] = latest['DENOM_CIA'].apply(_get_sector)

    for sector_name, sector_df in latest.groupby('_sector'):
        if len(sector_df) < 2:
            continue

        for metric in available_metrics:
            values = sector_df[['DENOM_CIA', metric]].dropna()
            if len(values) < 2:
                continue

            # n=2: z-score is always ±0.71 (ddof=1) regardless of gap size — use absolute gap
            if len(values) == 2:
                threshold = 10.0 if 'Margin' in metric else 15.0
                gap = abs(values[metric].iloc[0] - values[metric].iloc[1])
                if gap > threshold:
                    if 'Margin' in metric:
                        worse_idx = values[metric].idxmin()
                        better_idx = values[metric].idxmax()
                        verb = 'trails'
                    else:
                        worse_idx = values[metric].idxmax()
                        better_idx = values[metric].idxmin()
                        verb = 'exceeds'
                    worse_row = values.loc[worse_idx]
                    better_row = values.loc[better_idx]
                    finding = {
                        'company': worse_row['DENOM_CIA'],
                        'metric': metric,
                        'pattern': 'Peer divergence',
                        'company_value': round(worse_row[metric], 2),
                        'peer_value': round(better_row[metric], 2),
                        'gap_pp': round(gap, 2),
                        'severity': 'HIGH' if gap > (20.0 if 'Margin' in metric else 25.0) else 'MEDIUM',
                        'insight': (
                            f"{worse_row['DENOM_CIA']}: {metric.replace('_pct', '')} "
                            f"({worse_row[metric]:.1f}%) {verb} "
                            f"{better_row['DENOM_CIA']} ({better_row[metric]:.1f}%) "
                            f"by {gap:.1f}pp."
                        ),
                    }
                    if sector_map:
                        finding['sector'] = sector_name
                    findings.append(finding)
                continue  # skip z-score path for n=2

            mean_val = values[metric].mean()
            std_val = values[metric].std()

            for _, row in values.iterrows():
                if std_val > 0:
                    z_score = (row[metric] - mean_val) / std_val
                    if abs(z_score) > 1:
                        position = "above" if z_score > 0 else "below"
                        finding = {
                            'company': row['DENOM_CIA'],
                            'metric': metric,
                            'pattern': 'Peer divergence',
                            'company_value': round(row[metric], 2),
                            'peer_average': round(mean_val, 2),
                            'z_score': round(z_score, 2),
                            'severity': 'HIGH' if abs(z_score) > 2 else 'MEDIUM',
                            'insight': (
                                f"{row['DENOM_CIA']}: {metric.replace('_pct', '')} "
                                f"at {row[metric]:.1f}% is significantly {position} "
                                f"the {sector_name} peer average of {mean_val:.1f}% "
                                f"(z-score: {z_score:+.1f}). "
                                f"{'This could indicate superior operational efficiency or different business model.' if position == 'above' and 'Margin' in metric else 'Investigate structural disadvantages or strategic positioning differences.'}"
                            )
                        }
                        if sector_map:
                            finding['sector'] = sector_name
                        findings.append(finding)

    return findings


# =============================================================================
# Pattern 5: Anomaly Detection (Statistical Outliers)
# =============================================================================

def detect_anomalies(df: pd.DataFrame) -> list:
    """
    Flag individual data points that are statistical outliers.

    Uses IQR method (more robust than z-score for financial data
    which tends to have fat tails).
    """
    findings = []

    metric_cols = ['Gross_Margin_pct', 'EBIT_Margin_pct', 'COGS_pct_Revenue']
    available_metrics = [col for col in metric_cols if col in df.columns]

    for company in df['DENOM_CIA'].unique():
        comp = df[df['DENOM_CIA'] == company].sort_values('DT_REFER').copy()

        for metric in available_metrics:
            series = comp[metric].dropna()
            if len(series) < 6:
                continue

            q1 = series.quantile(0.25)
            q3 = series.quantile(0.75)
            iqr = q3 - q1
            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr

            outliers = comp[(comp[metric] < lower) | (comp[metric] > upper)]

            for _, row in outliers.iterrows():
                findings.append({
                    'company': company,
                    'metric': metric,
                    'pattern': 'Statistical anomaly',
                    'period': row['DT_REFER'],
                    'value': round(row[metric], 2),
                    'normal_range': f"{round(lower, 1)} - {round(upper, 1)}",
                    'severity': 'HIGH',
                    'insight': (
                        f"{company} ({row['DT_REFER']}): {metric.replace('_pct', '')} "
                        f"at {row[metric]:.1f}% is outside the normal range "
                        f"({lower:.1f}% to {upper:.1f}%). "
                        f"Investigate one-time items, impairments, or "
                        f"extraordinary events in this period."
                    )
                })

    return findings


# =============================================================================
# Pattern 6: YoY Same-Quarter Comparison
# =============================================================================

def analyze_yoy_comparison(
    df: pd.DataFrame, max_findings_per_company: int = 3
) -> list:
    """
    Compare same-quarter performance year-over-year to control for seasonality.

    Q3 2024 vs Q3 2023 is more informative than Q3 2024 vs Q2 2024 for
    businesses with seasonal cost structures (energy, maintenance cycles,
    ethylene/naphtha spot price exposure).

    Flags changes > 15pp YoY (capital-intensive commodity sectors see routine
    10-20pp swings; lower thresholds generate excessive noise).

    Args:
        max_findings_per_company: Keep only the top N most extreme YoY swings
                                  per company per metric (default 3).
    """
    findings = []

    if df.empty or 'DT_REFER' not in df.columns:
        return findings

    df = df.copy()
    df['DT_REFER_dt'] = pd.to_datetime(df['DT_REFER'], errors='coerce')
    df['year'] = df['DT_REFER_dt'].dt.year
    df['quarter'] = df['DT_REFER_dt'].dt.quarter

    metric_cols = ['Gross_Margin_pct', 'EBIT_Margin_pct']
    available = [c for c in metric_cols if c in df.columns]

    for company in df['DENOM_CIA'].unique():
        comp = df[df['DENOM_CIA'] == company].copy()

        for metric in available:
            company_metric_findings = []

            for quarter in range(1, 5):
                q_data = (
                    comp[comp['quarter'] == quarter]
                    .sort_values('year')[['year', metric]]
                    .dropna()
                )
                if len(q_data) < 2:
                    continue

                q_data = q_data.copy()
                q_data['yoy_change'] = q_data[metric].diff()

                for _, row in q_data.dropna(subset=['yoy_change']).iterrows():
                    if abs(row['yoy_change']) > 15:  # 15pp threshold for commodity sectors
                        direction = "improved" if row['yoy_change'] > 0 else "deteriorated"
                        company_metric_findings.append({
                            'company': company,
                            'metric': metric,
                            'pattern': 'YoY quarter comparison',
                            'period': f"Q{quarter} {int(row['year'])}",
                            'yoy_change_pp': round(row['yoy_change'], 2),
                            'current_value': round(row[metric], 2),
                            'severity': 'HIGH' if abs(row['yoy_change']) > 25 else 'MEDIUM',
                            'insight': (
                                f"{company}: {metric.replace('_pct', '')} in "
                                f"Q{quarter} {int(row['year'])} {direction} by "
                                f"{abs(row['yoy_change']):.1f}pp vs "
                                f"Q{quarter} {int(row['year']) - 1} "
                                f"(now {row[metric]:.1f}%). "
                                f"Same-quarter comparison controls for seasonality."
                            )
                        })

            # Keep only the most extreme swings per company+metric
            company_metric_findings.sort(
                key=lambda f: abs(f['yoy_change_pp']), reverse=True
            )
            findings.extend(company_metric_findings[:max_findings_per_company])

    return findings


# =============================================================================
# Report Generator
# =============================================================================

def generate_findings_report(
    all_findings: list,
    df: pd.DataFrame,
    quality_stats: dict = None,
):
    """Generate a findings report grouped by company.

    Structure:
        - Data Quality Summary (if quality_stats provided)
        - Findings by Company table
        - One section per company with HIGH findings first
        - Summary & Next Steps
    """
    report_path = OUTPUT_DIR / "pattern_discovery_report.md"

    high_count = sum(1 for f in all_findings if f.get('severity') == 'HIGH')
    medium_count = sum(1 for f in all_findings if f.get('severity') == 'MEDIUM')

    # Group findings by company
    by_company = defaultdict(list)
    for finding in all_findings:
        company = finding.get('company', 'Unknown')
        by_company[company].append(finding)

    severity_emoji = {'HIGH': '🔴', 'MEDIUM': '🟡'}

    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("# Pattern Discovery Report — Petrochemical Sector\n\n")
        f.write(f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M')}\n\n")
        f.write(f"**Companies analyzed:** {', '.join(df['DENOM_CIA'].unique())}\n\n")
        f.write(f"**Period:** {df['DT_REFER'].min()} to {df['DT_REFER'].max()}\n\n")
        f.write(
            f"**Total findings:** {len(all_findings)} "
            f"({high_count} high severity, {medium_count} medium)\n\n"
        )
        f.write("---\n\n")

        # Data quality summary
        if quality_stats:
            f.write("## Data Quality Summary\n\n")
            f.write("| Metric | Value |\n")
            f.write("|--------|-------|\n")
            f.write(f"| Raw DRE rows (post-ORDEM_EXERC filter) | {quality_stats.get('rows_raw', 'N/A'):,} |\n")
            f.write(f"| Rows after DFP/ITR dedup | {quality_stats.get('rows_after_dedup', 'N/A'):,} |\n")
            f.write(f"| Duplicates removed | {quality_stats.get('duplicates_removed', 'N/A'):,} |\n")
            f.write(f"| Companies | {', '.join(quality_stats.get('companies', []))} |\n")
            date_range = quality_stats.get('date_range', ('?', '?'))
            f.write(f"| Date range | {date_range[0]} to {date_range[1]} |\n")
            for doc_type, count in quality_stats.get('doc_types', {}).items():
                f.write(f"| {doc_type} periods | {count:,} |\n")
            missing = quality_stats.get('missing_revenue_pct', 0)
            f.write(f"| Missing revenue rows | {missing:.1f}% |\n")
            f.write("\n---\n\n")

        # Summary table
        f.write("## Findings by Company\n\n")
        f.write("| Company | 🔴 High | 🟡 Medium | Total |\n")
        f.write("|---------|---------|-----------|-------|\n")
        for company in sorted(by_company.keys()):
            company_findings = by_company[company]
            h = sum(1 for x in company_findings if x.get('severity') == 'HIGH')
            m = sum(1 for x in company_findings if x.get('severity') == 'MEDIUM')
            f.write(f"| {company} | {h} | {m} | {len(company_findings)} |\n")
        f.write("\n---\n\n")

        # One section per company
        skip_keys = {'company', 'pattern', 'insight', 'severity'}

        for company in sorted(by_company.keys()):
            company_findings = by_company[company]
            f.write(f"## {company}\n\n")

            # HIGH first, then MEDIUM
            sorted_findings = sorted(
                company_findings,
                key=lambda x: 0 if x.get('severity') == 'HIGH' else 1
            )

            for finding in sorted_findings:
                sev = finding.get('severity', 'MEDIUM')
                emoji = severity_emoji.get(sev, '⚪')
                f.write(f"### {emoji} {finding['pattern']} ({sev})\n\n")
                f.write(f"{finding['insight']}\n\n")

                data_items = [(k, v) for k, v in finding.items() if k not in skip_keys]
                if data_items:
                    for key, val in data_items:
                        f.write(f"- {key}: {val}\n")
                    f.write("\n")

            f.write("---\n\n")

        # Summary & Next Steps
        f.write("## Summary & Next Steps\n\n")
        f.write("These findings are based on public financial data (CVM/B3 filings). ")
        f.write("Key limitations of public data:\n\n")
        f.write("- Account-level detail only (no sub-ledger or cost center breakdown)\n")
        f.write("- Quarterly granularity (monthly patterns invisible)\n")
        f.write("- Consolidated view (subsidiary-level patterns hidden)\n")
        f.write("- No operational KPIs (production volumes, utilization rates)\n\n")
        f.write("**What internal data would unlock:**\n\n")
        f.write("- Cost center level decomposition of COGS\n")
        f.write("- Material cost vs labor vs overhead split\n")
        f.write("- Product line profitability\n")
        f.write("- Plant-level efficiency metrics\n")
        f.write("- Monthly seasonality patterns\n")
        f.write("- Transfer pricing between business units\n\n")
        f.write("*This is the gap between Layer 1 (what public data shows) and ")
        f.write("Layer 2 (what internal data reveals). The real value is in Layer 2.*\n")

    print(f"\n  Report saved: {report_path}")

    # Also save findings as structured CSV for further analysis
    if all_findings:
        findings_df = pd.DataFrame(all_findings)
        findings_csv = OUTPUT_DIR / "findings_structured.csv"
        findings_df.to_csv(findings_csv, index=False, encoding='utf-8-sig')
        print(f"  Structured findings: {findings_csv}")

    return report_path


# =============================================================================
# Post-processing helpers
# =============================================================================

def _cap_company_findings(
    findings: list, max_per_company: int, magnitude_key: str = None
) -> list:
    """Keep at most max_per_company findings per company, HIGH severity first."""
    by_company = defaultdict(list)
    for f in findings:
        by_company[f.get('company', '')].append(f)
    result = []
    for company_findings in by_company.values():
        sorted_f = sorted(
            company_findings,
            key=lambda f: (
                0 if f.get('severity') == 'HIGH' else 1,
                -abs(f.get(magnitude_key, 0)) if magnitude_key else 0,
            ),
        )
        result.extend(sorted_f[:max_per_company])
    return result


def _dedup_yoy_vs_anomalies(all_findings: list) -> list:
    """Drop YoY findings that duplicate a Statistical anomaly for the same company+period."""
    anomaly_keys = set()
    for f in all_findings:
        if f.get('pattern') == 'Statistical anomaly':
            try:
                dt = pd.to_datetime(f['period'])
                anomaly_keys.add((f['company'], dt.year, dt.quarter))
            except Exception:
                pass
    result = []
    for f in all_findings:
        if f.get('pattern') == 'YoY quarter comparison':
            try:
                parts = f['period'].split()   # "Q3 2024" → ['Q3', '2024']
                q, yr = int(parts[0][1:]), int(parts[1])
                if (f['company'], yr, q) in anomaly_keys:
                    continue
            except Exception:
                pass
        result.append(f)
    return result


# =============================================================================
# Main
# =============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("Pattern Discovery — EBITDA Driver Decomposition")
    print(f"Run date: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print("=" * 60)

    # Load the analysis data
    analysis_file = ANALYSIS_DIR / "ebitda_driver_analysis.csv"

    if not analysis_file.exists():
        print("\n  Error: Analysis file not found.")
        print("  Run 01_download_and_parse.py first.")
        exit(1)

    df = pd.read_csv(analysis_file)
    print(f"\n  Loaded {len(df)} rows for {df['DENOM_CIA'].nunique()} companies")

    # Split by period type — mixing annual and quarterly data in the same time
    # series inflates period-over-period changes and masks real trends.
    df['period_type'] = df['_doc_type'].map({'DFP': 'annual', 'ITR': 'quarterly'})
    df_annual = df[df['_doc_type'] == 'DFP'].copy()
    df_quarterly = df[df['_doc_type'] == 'ITR'].copy()
    print(f"  Annual (DFP): {len(df_annual)} rows | Quarterly (ITR): {len(df_quarterly)} rows")

    # Load quality stats if available (written by 01_download_and_parse.py)
    quality_stats = None
    quality_stats_path = ANALYSIS_DIR / "quality_stats.json"
    if quality_stats_path.exists():
        try:
            with open(quality_stats_path) as qf:
                quality_stats = json.load(qf)
            quality_stats['date_range'] = tuple(quality_stats['date_range'])
        except (json.JSONDecodeError, KeyError):
            quality_stats = None

    # Run all pattern detection (cap at 5 findings per company per pattern)
    all_findings = []

    print("\n  Running Pattern 1: Margin Trend Analysis (annual)...")
    p1 = analyze_margin_trends(df_annual, periods_per_year=1)
    all_findings.extend(_cap_company_findings(p1, 2, 'annual_change_pp'))

    print("  Running Pattern 2: Cost Composition Drift (annual)...")
    p2 = analyze_cost_drift(df_annual)
    all_findings.extend(_cap_company_findings(p2, 5, 'shift_pp'))

    print("  Running Pattern 3: Revenue-Cost Decoupling (annual)...")
    p3 = analyze_revenue_cost_decoupling(df_annual)
    all_findings.extend(_cap_company_findings(p3, 2, 'divergence_pp'))

    print("  Running Pattern 4: Peer Comparison (sector-based, latest period)...")
    p4 = analyze_peer_comparison(df, sector_map=SECTOR_MAP)
    all_findings.extend(_cap_company_findings(p4, 5, 'gap_pp'))

    print("  Running Pattern 5: Anomaly Detection (quarterly)...")
    p5 = detect_anomalies(df_quarterly)
    all_findings.extend(_cap_company_findings(p5, 2))

    print("  Running Pattern 6: YoY Quarter Comparison (quarterly)...")
    p6 = analyze_yoy_comparison(df_quarterly, max_findings_per_company=3)
    all_findings.extend(_cap_company_findings(p6, 3, 'yoy_change_pp'))

    # Post-processing: remove YoY findings that duplicate anomaly findings
    all_findings = _dedup_yoy_vs_anomalies(all_findings)

    print(f"\n  Total findings: {len(all_findings)}")

    # Generate report
    report_path = generate_findings_report(all_findings, df, quality_stats=quality_stats)

    print("\n" + "=" * 60)
    print("Pattern discovery complete.")
    print("=" * 60)
    print("\nNext steps:")
    print("  1. Review data/findings/pattern_discovery_report.md")
    print("  2. Bring findings to Claude for interpretation and storytelling")
    print("  3. Build presentation around the most compelling findings")
