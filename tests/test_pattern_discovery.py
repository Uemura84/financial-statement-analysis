"""
Tests for scripts/02_pattern_discovery.py

Covers all 6 pattern detection functions using synthetic DataFrames.
generate_findings_report is tested for file output using tmp_path.
"""

import pandas as pd
import numpy as np
import pytest
from unittest.mock import patch

from conftest import load_script

m = load_script("pattern_discovery", "02_pattern_discovery.py")

REVENUE_COL = "Receita de Venda de Bens e/ou Serviços"
COGS_COL = "Custo dos Bens e/ou Serviços Vendidos"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _margin_df(company, margin_values, col="Gross_Margin_pct"):
    """DataFrame with one company and a time series of margin values."""
    return pd.DataFrame({
        "DENOM_CIA": company,
        "DT_REFER": [f"2021-Q{i+1}" for i in range(len(margin_values))],
        col: margin_values,
    })


def _cost_df(company, cogs_values, sga_values=None):
    n = len(cogs_values)
    data = {
        "DENOM_CIA": company,
        "DT_REFER": [f"2021-Q{i+1}" for i in range(n)],
        "COGS_pct_Revenue": cogs_values,
    }
    if sga_values:
        data["SGA_pct_Revenue"] = sga_values
    return pd.DataFrame(data)


def _decoupling_df(company, revenues, cogs_values):
    n = len(revenues)
    return pd.DataFrame({
        "DENOM_CIA": company,
        "DT_REFER": [f"2021-Q{i+1}" for i in range(n)],
        REVENUE_COL: revenues,
        COGS_COL: cogs_values,
    })


def _peer_df(companies_margins: dict, col="Gross_Margin_pct"):
    """Build a DataFrame where each company has one row (latest period)."""
    rows = []
    for company, margin in companies_margins.items():
        rows.append({"DENOM_CIA": company, "DT_REFER": "2023-12-31", col: margin})
    return pd.DataFrame(rows)


def _quarterly_df(company, year_quarter_margins: dict, col="Gross_Margin_pct"):
    """Build quarterly DataFrame with proper date strings for YoY testing.

    Args:
        year_quarter_margins: {(year, quarter): margin_value}
    """
    month_map = {1: "03", 2: "06", 3: "09", 4: "12"}
    rows = []
    for (year, quarter), margin in year_quarter_margins.items():
        rows.append({
            "DENOM_CIA": company,
            "DT_REFER": f"{year}-{month_map[quarter]}-30",
            col: margin,
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# analyze_margin_trends
# ---------------------------------------------------------------------------

class TestAnalyzeMarginTrends:
    def test_detects_compression(self):
        # Slope ≈ -3/period → annual_change (×4) ≈ -12pp → HIGH
        df = _margin_df("BRASKEM", [40, 37, 34, 31, 28, 25])
        findings = m.analyze_margin_trends(df)
        assert any(f["pattern"] == "Margin compression" for f in findings)

    def test_detects_expansion(self):
        df = _margin_df("BRASKEM", [20, 23, 26, 29, 32, 35])
        findings = m.analyze_margin_trends(df)
        assert any(f["pattern"] == "Margin expansion" for f in findings)

    def test_detects_high_volatility(self):
        df = _margin_df("BRASKEM", [10, 25, 10, 25, 10, 25])
        findings = m.analyze_margin_trends(df)
        assert any(f["pattern"] == "High margin volatility" for f in findings)

    def test_stable_margins_produce_no_findings(self):
        df = _margin_df("BRASKEM", [30.0, 30.1, 29.9, 30.2, 30.0, 30.1])
        findings = m.analyze_margin_trends(df)
        assert findings == []

    def test_insufficient_data_skipped(self):
        df = _margin_df("BRASKEM", [30, 28, 26])  # only 3 periods
        findings = m.analyze_margin_trends(df)
        assert findings == []

    def test_finding_includes_company_name(self):
        df = _margin_df("BRASKEM S.A.", [40, 35, 30, 25, 20, 15])
        findings = m.analyze_margin_trends(df)
        assert all("BRASKEM" in f["company"] for f in findings)

    def test_works_with_ebit_margin_col(self):
        df = _margin_df("BRASKEM", [20, 17, 14, 11, 8, 5], col="EBIT_Margin_pct")
        findings = m.analyze_margin_trends(df)
        assert any(f["metric"] == "EBIT_Margin_pct" for f in findings)

    def test_periods_per_year_affects_annual_change(self):
        # Same slope; annual_change should be slope×1 vs slope×4
        df = _margin_df("BRASKEM", [40, 37, 34, 31, 28, 25])
        findings_q = m.analyze_margin_trends(df, periods_per_year=4)
        findings_a = m.analyze_margin_trends(df, periods_per_year=1)
        # Quarterly: annual_change ≈ -12; Annual: annual_change ≈ -3
        trend_q = next(f for f in findings_q if "Margin" in f["pattern"])
        trend_a = next(f for f in findings_a if "Margin" in f["pattern"])
        assert abs(trend_q["annual_change_pp"]) > abs(trend_a["annual_change_pp"])


# ---------------------------------------------------------------------------
# analyze_cost_drift
# ---------------------------------------------------------------------------

class TestAnalyzeCostDrift:
    def test_detects_cogs_increase(self):
        df = _cost_df("BRASKEM", [60, 62, 64, 66, 68, 70])
        findings = m.analyze_cost_drift(df)
        assert any(f["pattern"] == "Cost composition drift" for f in findings)

    def test_detects_cogs_decrease(self):
        df = _cost_df("BRASKEM", [70, 68, 66, 64, 62, 60])
        findings = m.analyze_cost_drift(df)
        assert any(f["pattern"] == "Cost composition drift" for f in findings)

    def test_stable_costs_no_findings(self):
        df = _cost_df("BRASKEM", [65.0, 65.1, 64.9, 65.2, 65.0, 65.1])
        findings = m.analyze_cost_drift(df)
        assert findings == []

    def test_insufficient_data_skipped(self):
        df = _cost_df("BRASKEM", [60, 65, 70])
        findings = m.analyze_cost_drift(df)
        assert findings == []

    def test_detects_negative_correlation_between_cost_categories(self):
        cogs = [60, 62, 64, 66, 68, 70]
        sga  = [15, 13, 11,  9,  7,  5]
        df = _cost_df("BRASKEM", cogs, sga)
        findings = m.analyze_cost_drift(df)
        reclassification = [f for f in findings if f["pattern"] == "Potential cost reclassification"]
        assert len(reclassification) > 0
        assert reclassification[0]["correlation"] < -0.5

    def test_finding_shift_values_are_correct(self):
        df = _cost_df("BRASKEM", [60, 62, 64, 66, 68, 70])
        findings = [f for f in m.analyze_cost_drift(df) if f["pattern"] == "Cost composition drift"]
        assert abs(findings[0]["first_half_avg"] - 62.0) < 0.1
        assert abs(findings[0]["second_half_avg"] - 68.0) < 0.1

    def test_insight_uses_deterioration_for_cost_increase(self):
        df = _cost_df("BRASKEM", [60, 62, 64, 66, 68, 70])
        findings = [f for f in m.analyze_cost_drift(df) if f["pattern"] == "Cost composition drift"]
        assert "deterioration" in findings[0]["insight"]

    def test_insight_uses_improvement_for_cost_decrease(self):
        df = _cost_df("BRASKEM", [70, 68, 66, 64, 62, 60])
        findings = [f for f in m.analyze_cost_drift(df) if f["pattern"] == "Cost composition drift"]
        assert "improvement" in findings[0]["insight"]


# ---------------------------------------------------------------------------
# analyze_revenue_cost_decoupling
# ---------------------------------------------------------------------------

class TestAnalyzeRevenueCostDecoupling:
    def test_detects_cogs_growing_faster_than_revenue(self):
        revenues = [1000, 1050, 1103, 1158, 1216]
        cogs     = [700,   840,  1008, 1210, 1452]
        df = _decoupling_df("BRASKEM", revenues, cogs)
        findings = m.analyze_revenue_cost_decoupling(df)
        assert len(findings) > 0
        assert all(f["pattern"] == "Revenue-cost decoupling" for f in findings)

    def test_proportional_changes_produce_no_findings(self):
        revenues = [1000, 1050, 1103, 1158]
        cogs     = [700,   735,  772,  810]
        df = _decoupling_df("BRASKEM", revenues, cogs)
        findings = m.analyze_revenue_cost_decoupling(df)
        assert findings == []

    def test_missing_revenue_column_returns_empty(self):
        df = pd.DataFrame({
            "DENOM_CIA": ["BRASKEM"] * 4,
            "DT_REFER": ["2021-Q1", "2021-Q2", "2021-Q3", "2021-Q4"],
            COGS_COL: [700, 735, 772, 810],
        })
        findings = m.analyze_revenue_cost_decoupling(df)
        assert findings == []

    def test_insufficient_data_skipped(self):
        df = _decoupling_df("BRASKEM", [1000, 1050, 1100], [700, 735, 770])
        findings = m.analyze_revenue_cost_decoupling(df)
        assert findings == []

    def test_finding_includes_period(self):
        revenues = [1000, 1050, 1103, 1158, 1216]
        cogs     = [700,   840,  1008, 1210, 1452]
        df = _decoupling_df("BRASKEM", revenues, cogs)
        findings = m.analyze_revenue_cost_decoupling(df)
        assert all("period" in f for f in findings)


# ---------------------------------------------------------------------------
# analyze_peer_comparison
# ---------------------------------------------------------------------------

class TestAnalyzePeerComparison:
    def test_detects_outlier_above_peers(self):
        df = _peer_df({"Company A": 20.0, "Company B": 22.0, "Company C": 60.0})
        findings = m.analyze_peer_comparison(df)
        outliers = [f for f in findings if f["company"] == "Company C"]
        assert len(outliers) > 0
        assert outliers[0]["z_score"] > 1

    def test_detects_outlier_below_peers(self):
        df = _peer_df({"Company A": 40.0, "Company B": 38.0, "Company C": 5.0})
        findings = m.analyze_peer_comparison(df)
        outliers = [f for f in findings if f["company"] == "Company C"]
        assert len(outliers) > 0
        assert outliers[0]["z_score"] < -1

    def test_single_company_returns_empty(self):
        df = _peer_df({"Company A": 30.0})
        findings = m.analyze_peer_comparison(df)
        assert findings == []

    def test_identical_peers_produce_no_findings(self):
        df = _peer_df({"Company A": 30.0, "Company B": 30.0, "Company C": 30.0})
        findings = m.analyze_peer_comparison(df)
        assert findings == []

    def test_finding_includes_peer_average(self):
        df = _peer_df({"Company A": 20.0, "Company B": 20.0, "Company C": 60.0})
        findings = m.analyze_peer_comparison(df)
        assert all("peer_average" in f for f in findings)

    def test_sector_map_isolates_comparison_within_sector(self):
        # BRASKEM and UNIPAR are both Petrochemical with similar margins.
        # SUZANO is Pulp & Paper with a very different margin.
        # Without sector_map: SUZANO's high margin drags BRASKEM below avg → finding.
        # With sector_map: BRASKEM/UNIPAR only compare with each other → no outlier.
        df = _peer_df({
            "BRASKEM S.A.":  20.0,
            "UNIPAR S.A.":   22.0,
            "SUZANO S.A.":   50.0,
        })
        sector_map = {"BRASKEM": "Petrochemical", "UNIPAR": "Petrochemical", "SUZANO": "Pulp"}
        findings = m.analyze_peer_comparison(df, sector_map=sector_map)

        petrochem_findings = [f for f in findings if f.get("sector") == "Petrochemical"]
        # Two similar companies in same sector → std too small for z > 1 → no findings
        assert len(petrochem_findings) == 0

        # SUZANO is alone in its sector → single company → no findings either
        pulp_findings = [f for f in findings if f.get("sector") == "Pulp"]
        assert len(pulp_findings) == 0

    def test_sector_map_adds_sector_field_to_findings(self):
        df = _peer_df({"BRASKEM S.A.": 10.0, "UNIPAR S.A.": 40.0})
        sector_map = {"BRASKEM": "Petrochemical", "UNIPAR": "Petrochemical"}
        findings = m.analyze_peer_comparison(df, sector_map=sector_map)
        if findings:
            assert all("sector" in f for f in findings)

    def test_n2_large_margin_gap_produces_finding(self):
        # 30pp gap > 10pp threshold → should flag
        df = _peer_df({"BRASKEM S.A.": 10.0, "UNIPAR S.A.": 40.0})
        findings = m.analyze_peer_comparison(df)
        assert len(findings) > 0

    def test_n2_small_margin_gap_produces_no_finding(self):
        # 5pp gap < 10pp threshold → should not flag
        df = _peer_df({"BRASKEM S.A.": 28.0, "UNIPAR S.A.": 33.0})
        findings = m.analyze_peer_comparison(df)
        assert findings == []

    def test_n2_finding_has_gap_pp_field(self):
        # n=2 findings carry gap_pp instead of z_score
        df = _peer_df({"BRASKEM S.A.": 10.0, "UNIPAR S.A.": 40.0})
        findings = m.analyze_peer_comparison(df)
        assert len(findings) > 0
        assert "gap_pp" in findings[0]
        assert "z_score" not in findings[0]


# ---------------------------------------------------------------------------
# detect_anomalies
# ---------------------------------------------------------------------------

class TestDetectAnomalies:
    def test_detects_high_outlier(self):
        df = _margin_df("BRASKEM", [20, 21, 20, 22, 21, 80])
        findings = m.detect_anomalies(df)
        assert len(findings) > 0
        assert findings[0]["value"] == 80.0

    def test_detects_low_outlier(self):
        df = _margin_df("BRASKEM", [20, 21, 20, 22, 21, -20])
        findings = m.detect_anomalies(df)
        assert len(findings) > 0
        assert findings[0]["value"] == -20.0

    def test_no_outliers_returns_empty(self):
        df = _margin_df("BRASKEM", [20, 21, 22, 20, 21, 22])
        findings = m.detect_anomalies(df)
        assert findings == []

    def test_insufficient_data_skipped(self):
        df = _margin_df("BRASKEM", [20, 21, 80, 20, 21])
        findings = m.detect_anomalies(df)
        assert findings == []

    def test_finding_includes_normal_range(self):
        df = _margin_df("BRASKEM", [20, 21, 20, 22, 21, 80])
        findings = m.detect_anomalies(df)
        assert "normal_range" in findings[0]

    def test_finding_severity_is_high(self):
        df = _margin_df("BRASKEM", [20, 21, 20, 22, 21, 80])
        findings = m.detect_anomalies(df)
        assert all(f["severity"] == "HIGH" for f in findings)


# ---------------------------------------------------------------------------
# analyze_yoy_comparison
# ---------------------------------------------------------------------------

class TestAnalyzeYoyComparison:
    def test_detects_large_yoy_drop(self):
        # Q3 2023: 30%, Q3 2024: 3% → -27pp YoY → HIGH (> 25pp threshold)
        df = _quarterly_df("BRASKEM", {
            (2023, 3): 30.0,
            (2023, 1): 28.0,  # noise
            (2024, 3): 3.0,
            (2024, 1): 27.0,  # noise
        })
        findings = m.analyze_yoy_comparison(df)
        yoy = [f for f in findings if f["pattern"] == "YoY quarter comparison"]
        q3_findings = [f for f in yoy if "Q3" in f["period"] and "2024" in f["period"]]
        assert len(q3_findings) > 0
        assert q3_findings[0]["severity"] == "HIGH"

    def test_detects_large_yoy_improvement(self):
        # Q2 2023: 20%, Q2 2024: 37% → +17pp YoY → MEDIUM (> 15pp threshold)
        df = _quarterly_df("BRASKEM", {(2023, 2): 20.0, (2024, 2): 37.0})
        findings = m.analyze_yoy_comparison(df)
        assert any(f["pattern"] == "YoY quarter comparison" for f in findings)

    def test_small_yoy_change_produces_no_findings(self):
        # Q1 2023: 30%, Q1 2024: 31% → 1pp → below threshold
        df = _quarterly_df("BRASKEM", {(2023, 1): 30.0, (2024, 1): 31.0})
        findings = m.analyze_yoy_comparison(df)
        assert findings == []

    def test_below_new_threshold_produces_no_findings(self):
        # 14pp gap — above old 5pp threshold but below new 15pp threshold
        df = _quarterly_df("BRASKEM", {(2023, 1): 30.0, (2024, 1): 16.0})
        assert m.analyze_yoy_comparison(df) == []

    def test_max_findings_per_company_limits_results(self):
        # 4 quarters of big swings (all > 15pp) → only top 2 kept per metric
        data = {(2022, q): 30.0 for q in range(1, 5)}
        data.update({(2023, 1): 5.0, (2023, 2): 6.0, (2023, 3): 7.0, (2023, 4): 8.0})
        df = _quarterly_df("BRASKEM", data)
        findings = m.analyze_yoy_comparison(df, max_findings_per_company=2)
        assert len(findings) <= 2

    def test_single_year_skipped(self):
        # Only one year of data → no prior year to compare to
        df = _quarterly_df("BRASKEM", {(2023, 1): 30.0, (2023, 2): 28.0})
        findings = m.analyze_yoy_comparison(df)
        assert findings == []

    def test_empty_dataframe_returns_empty(self):
        assert m.analyze_yoy_comparison(pd.DataFrame()) == []

    def test_finding_includes_period_label(self):
        df = _quarterly_df("BRASKEM", {(2023, 3): 30.0, (2024, 3): 10.0})
        findings = m.analyze_yoy_comparison(df)
        assert any("Q3" in f["period"] for f in findings)


# ---------------------------------------------------------------------------
# generate_findings_report
# ---------------------------------------------------------------------------

class TestGenerateFindingsReport:
    def _sample_df(self):
        return pd.DataFrame({
            "DENOM_CIA": ["BRASKEM"],
            "DT_REFER": ["2023-12-31"],
        })

    def test_creates_markdown_report(self, tmp_path, monkeypatch):
        monkeypatch.setattr(m, "OUTPUT_DIR", tmp_path)
        findings = [{
            "company": "BRASKEM",
            "pattern": "Margin compression",
            "severity": "HIGH",
            "insight": "Test insight.",
        }]
        m.generate_findings_report(findings, self._sample_df())
        report = tmp_path / "pattern_discovery_report.md"
        assert report.exists()
        content = report.read_text(encoding="utf-8")
        assert "BRASKEM" in content
        assert "HIGH" in content  # appears in "### 🔴 Margin compression (HIGH)"

    def test_report_is_grouped_by_company(self, tmp_path, monkeypatch):
        monkeypatch.setattr(m, "OUTPUT_DIR", tmp_path)
        findings = [
            {"company": "BRASKEM", "pattern": "P1", "severity": "HIGH", "insight": "i1"},
            {"company": "UNIPAR", "pattern": "P2", "severity": "MEDIUM", "insight": "i2"},
        ]
        m.generate_findings_report(findings, pd.DataFrame({
            "DENOM_CIA": ["BRASKEM", "UNIPAR"],
            "DT_REFER": ["2023-12-31", "2023-12-31"],
        }))
        content = (tmp_path / "pattern_discovery_report.md").read_text(encoding="utf-8")
        assert "## BRASKEM" in content
        assert "## UNIPAR" in content

    def test_report_includes_quality_summary_when_provided(self, tmp_path, monkeypatch):
        monkeypatch.setattr(m, "OUTPUT_DIR", tmp_path)
        quality_stats = {
            "rows_raw": 1000,
            "rows_after_dedup": 800,
            "duplicates_removed": 200,
            "companies": ["BRASKEM"],
            "date_range": ("2020-01-01", "2024-12-31"),
            "doc_types": {"DFP": 30, "ITR": 770},
            "missing_revenue_pct": 0.5,
        }
        m.generate_findings_report([], self._sample_df(), quality_stats=quality_stats)
        content = (tmp_path / "pattern_discovery_report.md").read_text(encoding="utf-8")
        assert "Data Quality Summary" in content
        assert "200" in content  # duplicates_removed

    def test_report_skips_quality_summary_when_none(self, tmp_path, monkeypatch):
        monkeypatch.setattr(m, "OUTPUT_DIR", tmp_path)
        m.generate_findings_report([], self._sample_df(), quality_stats=None)
        content = (tmp_path / "pattern_discovery_report.md").read_text(encoding="utf-8")
        assert "Data Quality Summary" not in content

    def test_creates_structured_csv(self, tmp_path, monkeypatch):
        monkeypatch.setattr(m, "OUTPUT_DIR", tmp_path)
        findings = [{"company": "BRASKEM", "pattern": "X", "severity": "HIGH", "insight": "Y"}]
        m.generate_findings_report(findings, self._sample_df())
        assert (tmp_path / "findings_structured.csv").exists()

    def test_empty_findings_skips_csv(self, tmp_path, monkeypatch):
        monkeypatch.setattr(m, "OUTPUT_DIR", tmp_path)
        m.generate_findings_report([], self._sample_df())
        assert not (tmp_path / "findings_structured.csv").exists()


# ---------------------------------------------------------------------------
# _cap_company_findings
# ---------------------------------------------------------------------------

class TestCapCompanyFindings:
    def test_caps_per_company(self):
        findings = [{"company": "A", "severity": "MEDIUM", "val": i} for i in range(6)]
        result = m._cap_company_findings(findings, 3, "val")
        assert len(result) == 3

    def test_keeps_high_severity_first(self):
        findings = [
            {"company": "A", "severity": "MEDIUM", "val": 10},
            {"company": "A", "severity": "HIGH", "val": 3},
            {"company": "A", "severity": "MEDIUM", "val": 8},
        ]
        result = m._cap_company_findings(findings, 2, "val")
        assert len(result) == 2
        assert result[0]["severity"] == "HIGH"

    def test_does_not_cap_when_under_limit(self):
        findings = [{"company": "A", "severity": "HIGH", "val": i} for i in range(3)]
        result = m._cap_company_findings(findings, 5, "val")
        assert len(result) == 3

    def test_multiple_companies_capped_independently(self):
        findings = (
            [{"company": "A", "severity": "HIGH", "val": i} for i in range(6)] +
            [{"company": "B", "severity": "HIGH", "val": i} for i in range(2)]
        )
        result = m._cap_company_findings(findings, 3, "val")
        assert sum(1 for f in result if f["company"] == "A") == 3
        assert sum(1 for f in result if f["company"] == "B") == 2


# ---------------------------------------------------------------------------
# _dedup_yoy_vs_anomalies
# ---------------------------------------------------------------------------

class TestDedupYoyVsAnomalies:
    def test_removes_yoy_when_anomaly_exists_same_period(self):
        findings = [
            {"company": "A", "pattern": "Statistical anomaly", "period": "2024-09-30"},
            {"company": "A", "pattern": "YoY quarter comparison", "period": "Q3 2024",
             "yoy_change_pp": 20},
        ]
        result = m._dedup_yoy_vs_anomalies(findings)
        assert all(f["pattern"] != "YoY quarter comparison" for f in result)

    def test_keeps_yoy_when_no_anomaly_overlap(self):
        findings = [
            {"company": "A", "pattern": "YoY quarter comparison", "period": "Q3 2024",
             "yoy_change_pp": 20},
        ]
        assert len(m._dedup_yoy_vs_anomalies(findings)) == 1

    def test_always_keeps_anomaly_finding(self):
        findings = [
            {"company": "A", "pattern": "Statistical anomaly", "period": "2024-09-30"},
            {"company": "A", "pattern": "YoY quarter comparison", "period": "Q3 2024"},
        ]
        result = m._dedup_yoy_vs_anomalies(findings)
        assert any(f["pattern"] == "Statistical anomaly" for f in result)

    def test_different_company_yoy_not_removed(self):
        findings = [
            {"company": "A", "pattern": "Statistical anomaly", "period": "2024-09-30"},
            {"company": "B", "pattern": "YoY quarter comparison", "period": "Q3 2024"},
        ]
        result = m._dedup_yoy_vs_anomalies(findings)
        assert any(f["pattern"] == "YoY quarter comparison" for f in result)
