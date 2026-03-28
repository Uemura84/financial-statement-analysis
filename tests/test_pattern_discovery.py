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

    def test_data_artifact_flagged_as_low_confidence(self):
        # COGS > 100% → DATA_ISSUE, LOW
        df = _margin_df("BRASKEM", [80, 81, 82, 83, 84, 120], col="COGS_pct_Revenue")
        findings = m.detect_anomalies(df)
        artifact = [f for f in findings if f["value"] == 120.0]
        assert len(artifact) > 0
        assert artifact[0]["anomaly_type"] == "DATA_ISSUE"
        assert artifact[0]["confidence_score"] == "LOW"

    def test_isolated_anomaly_is_one_time_event(self):
        # Single outlier, no adjacent outliers → LOW_CONFIDENCE_SIGNAL, MEDIUM
        df = _margin_df("BRASKEM", [20, 21, 20, 22, 21, 80])
        findings = m.detect_anomalies(df)
        assert findings[0]["anomaly_type"] == "LOW_CONFIDENCE_SIGNAL"
        assert findings[0]["confidence_score"] == "MEDIUM"

    def test_consecutive_anomalies_are_structural(self):
        # 6 normal values + 2 adjacent outliers at the end → VALID_SIGNAL, HIGH
        # Needs enough normal points so IQR is tight and 80/85 are clearly outliers
        df = _margin_df("BRASKEM", [20, 21, 20, 21, 20, 21, 80, 85])
        findings = m.detect_anomalies(df)
        structural = [f for f in findings if f.get("anomaly_type") == "VALID_SIGNAL"]
        assert len(structural) >= 1
        assert all(f["confidence_score"] == "HIGH" for f in structural)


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


# ---------------------------------------------------------------------------
# _add_confidence_scores
# ---------------------------------------------------------------------------

class TestAddConfidenceScores:
    def test_high_magnitude_gets_high_confidence(self):
        # shift_pp = 12 → ratio = 4.0 × base 3pp → HIGH
        f = {"pattern": "Cost composition drift", "shift_pp": 12.0}
        m._add_confidence_scores([f])
        assert f["confidence_score"] == "HIGH"

    def test_low_magnitude_gets_low_confidence(self):
        # shift_pp = 3.2 → ratio = 1.07 < 1.3 → LOW
        f = {"pattern": "Cost composition drift", "shift_pp": 3.2}
        m._add_confidence_scores([f])
        assert f["confidence_score"] == "LOW"

    def test_medium_magnitude_gets_medium_confidence(self):
        # shift_pp = 5.0 → ratio = 1.67, between 1.3 and 2.0 → MEDIUM
        f = {"pattern": "Cost composition drift", "shift_pp": 5.0}
        m._add_confidence_scores([f])
        assert f["confidence_score"] == "MEDIUM"

    def test_peer_divergence_n2_uses_gap_pp(self):
        # gap_pp = 25 for margin metric (base = 10) → ratio = 2.5 → HIGH
        f = {"pattern": "Peer divergence", "gap_pp": 25.0, "metric": "Gross_Margin_pct"}
        m._add_confidence_scores([f])
        assert f["confidence_score"] == "HIGH"

    def test_existing_confidence_not_overwritten(self):
        # Statistical anomaly already has confidence_score → must not be overwritten
        f = {"pattern": "Statistical anomaly", "confidence_score": "LOW"}
        m._add_confidence_scores([f])
        assert f["confidence_score"] == "LOW"


# ---------------------------------------------------------------------------
# synthesize_company_narratives
# ---------------------------------------------------------------------------

class TestSynthesizeCompanyNarratives:
    def test_returns_one_narrative_per_company(self):
        findings = [
            {"company": "BRASKEM", "pattern": "Margin compression",
             "annual_change_pp": -4.0, "current_level": 5.0, "metric": "EBIT_Margin_pct"},
        ]
        result = m.synthesize_company_narratives(findings, pd.DataFrame())
        assert len(result) == 1
        assert result[0]["pattern"] == "Company Narrative"

    def test_narrative_severity_and_confidence(self):
        findings = [{"company": "A", "pattern": "Margin compression",
                     "annual_change_pp": -3.0, "current_level": 10.0,
                     "metric": "Gross_Margin_pct"}]
        result = m.synthesize_company_narratives(findings, pd.DataFrame())
        assert result[0]["severity"] == "SUMMARY"
        assert result[0]["confidence_score"] == "SUMMARY"

    def test_empty_findings_returns_empty(self):
        assert m.synthesize_company_narratives([], pd.DataFrame()) == []

    def test_drift_and_compression_combined_signals_deterioration(self):
        findings = [
            {"company": "A", "pattern": "Cost composition drift",
             "metric": "COGS_pct_Revenue", "shift_pp": 8.0,
             "first_half_avg": 70.0, "second_half_avg": 78.0},
            {"company": "A", "pattern": "Margin compression",
             "metric": "EBIT_Margin_pct", "annual_change_pp": -3.0, "current_level": 5.0},
        ]
        result = m.synthesize_company_narratives(findings, pd.DataFrame())
        assert "deteriorating" in result[0]["insight"]

    def test_two_companies_produce_two_narratives(self):
        findings = [
            {"company": "A", "pattern": "Margin compression",
             "annual_change_pp": -3.0, "current_level": 10.0, "metric": "Gross_Margin_pct"},
            {"company": "B", "pattern": "Margin compression",
             "annual_change_pp": -2.5, "current_level": 8.0, "metric": "Gross_Margin_pct"},
        ]
        result = m.synthesize_company_narratives(findings, pd.DataFrame())
        assert len(result) == 2
        companies = {r["company"] for r in result}
        assert companies == {"A", "B"}


# ---------------------------------------------------------------------------
# generate_findings_report — confidence + narrative additions
# ---------------------------------------------------------------------------

class TestGenerateFindingsReportConfidence:
    def _sample_df(self):
        return pd.DataFrame({"DENOM_CIA": ["A"], "DT_REFER": ["2023-12-31"]})

    def test_low_confidence_in_separate_section(self, tmp_path, monkeypatch):
        monkeypatch.setattr(m, "OUTPUT_DIR", tmp_path)
        findings = [
            {"company": "A", "pattern": "Statistical anomaly", "severity": "HIGH",
             "confidence_score": "LOW", "anomaly_type": "DATA_ISSUE",
             "insight": "low confidence finding"},
            {"company": "A", "pattern": "Margin compression", "severity": "HIGH",
             "confidence_score": "HIGH", "insight": "high confidence finding"},
        ]
        m.generate_findings_report(findings, self._sample_df())
        content = (tmp_path / "pattern_discovery_report.md").read_text(encoding="utf-8")
        assert "Low Confidence" in content
        assert "low confidence finding" in content

    def test_low_confidence_excluded_from_company_section(self, tmp_path, monkeypatch):
        monkeypatch.setattr(m, "OUTPUT_DIR", tmp_path)
        findings = [
            {"company": "A", "pattern": "Statistical anomaly", "severity": "HIGH",
             "confidence_score": "LOW", "anomaly_type": "DATA_ISSUE",
             "insight": "should be in low conf section only"},
        ]
        m.generate_findings_report(findings, self._sample_df())
        content = (tmp_path / "pattern_discovery_report.md").read_text(encoding="utf-8")
        # The LOW finding must NOT appear inside the company section (## A)
        company_section_end = content.index("---", content.index("## A"))
        company_section = content[content.index("## A"):company_section_end]
        assert "should be in low conf section only" not in company_section

    def test_narrative_at_top_of_company_section(self, tmp_path, monkeypatch):
        monkeypatch.setattr(m, "OUTPUT_DIR", tmp_path)
        findings = [
            {"company": "A", "pattern": "Company Narrative", "severity": "SUMMARY",
             "confidence_score": "SUMMARY", "insight": "The company narrative."},
            {"company": "A", "pattern": "Margin compression", "severity": "HIGH",
             "confidence_score": "HIGH", "insight": "A regular finding."},
        ]
        m.generate_findings_report(findings, self._sample_df())
        content = (tmp_path / "pattern_discovery_report.md").read_text(encoding="utf-8")
        assert content.index("The company narrative.") < content.index("A regular finding.")

    def test_macro_environment_section_in_report(self, tmp_path, monkeypatch):
        monkeypatch.setattr(m, "OUTPUT_DIR", tmp_path)
        findings = [{"company": "A", "pattern": "Margin compression", "severity": "HIGH",
                     "confidence_score": "HIGH", "insight": "A finding."}]
        m.generate_findings_report(findings, self._sample_df())
        content = (tmp_path / "pattern_discovery_report.md").read_text(encoding="utf-8")
        assert "Macro Environment" in content
        # Macro Environment section appears before the company section
        assert content.index("Macro Environment") < content.index("## A")


# ---------------------------------------------------------------------------
# _get_macro_context
# ---------------------------------------------------------------------------

class TestGetMacroContext:
    def test_q_format_h1(self):
        ctx = m._get_macro_context("Q1 2022")
        assert ctx != ''
        assert ctx == m.MACRO_CONTEXT["2022-H1"]

    def test_q_format_h2(self):
        ctx = m._get_macro_context("Q3 2022")
        assert ctx != ''
        assert ctx == m.MACRO_CONTEXT["2022-H2"]

    def test_q2_is_h1(self):
        ctx = m._get_macro_context("Q2 2021")
        assert ctx == m.MACRO_CONTEXT["2021-H1"]

    def test_q4_is_h2(self):
        ctx = m._get_macro_context("Q4 2020")
        assert ctx == m.MACRO_CONTEXT["2020-H2"]

    def test_date_format_h1(self):
        ctx = m._get_macro_context("2021-03-31")
        assert ctx == m.MACRO_CONTEXT["2021-H1"]

    def test_date_format_h2(self):
        ctx = m._get_macro_context("2022-09-30")
        assert ctx == m.MACRO_CONTEXT["2022-H2"]

    def test_unknown_period_returns_empty(self):
        assert m._get_macro_context("2099-01-01") == ''

    def test_invalid_string_returns_empty(self):
        assert m._get_macro_context("not a date") == ''


# ---------------------------------------------------------------------------
# _add_macro_context_to_findings
# ---------------------------------------------------------------------------

class TestAddMacroContextToFindings:
    def test_statistical_anomaly_gets_context(self):
        findings = [{"pattern": "Statistical anomaly", "period": "2022-09-30",
                     "insight": "Original insight."}]
        m._add_macro_context_to_findings(findings)
        assert "Macro context" in findings[0]["insight"]
        assert "macro_context" in findings[0]

    def test_revenue_cost_decoupling_gets_context(self):
        findings = [{"pattern": "Revenue-cost decoupling", "period": "2021-06-30",
                     "insight": "Decoupling found."}]
        m._add_macro_context_to_findings(findings)
        assert "Macro context" in findings[0]["insight"]

    def test_yoy_finding_gets_context(self):
        findings = [{"pattern": "YoY quarter comparison", "period": "Q3 2021",
                     "insight": "YoY finding."}]
        m._add_macro_context_to_findings(findings)
        assert "Macro context" in findings[0]["insight"]

    def test_non_period_finding_unchanged(self):
        findings = [{"pattern": "Margin compression", "insight": "A finding."}]
        original = findings[0]["insight"]
        m._add_macro_context_to_findings(findings)
        assert findings[0]["insight"] == original
        assert "macro_context" not in findings[0]

    def test_unknown_period_does_not_add_context(self):
        findings = [{"pattern": "Statistical anomaly", "period": "2099-03-31",
                     "insight": "Future finding."}]
        original = findings[0]["insight"]
        m._add_macro_context_to_findings(findings)
        assert findings[0]["insight"] == original


# ---------------------------------------------------------------------------
# TestValidateMetricRanges
# ---------------------------------------------------------------------------

class TestValidateMetricRanges:
    def _clean_row(self):
        return pd.DataFrame([{
            "DENOM_CIA": "BRASKEM",
            "DT_REFER": "2023-12-31",
            "Gross_Margin_pct": 25.0,
            "EBIT_Margin_pct": 10.0,
            "COGS_pct_Revenue": 75.0,
            "SGA_pct_Revenue": 8.0,
        }])

    def test_clean_row_has_no_flags(self):
        df = self._clean_row()
        result = m.validate_metric_ranges(df)
        assert result.iloc[0]["_plausibility_flags"] == ""
        assert result.iloc[0]["_has_plausibility_issue"] == False

    def test_implausible_gross_margin_flagged(self):
        df = self._clean_row()
        df.loc[0, "Gross_Margin_pct"] = 120.0
        result = m.validate_metric_ranges(df)
        assert result.iloc[0]["_has_plausibility_issue"] == True

    def test_implausible_cogs_flagged(self):
        df = self._clean_row()
        df.loc[0, "COGS_pct_Revenue"] = 150.0
        result = m.validate_metric_ranges(df)
        assert result.iloc[0]["_has_plausibility_issue"] == True

    def test_multiple_issues_semicolon_separated(self):
        df = self._clean_row()
        df.loc[0, "Gross_Margin_pct"] = 120.0
        df.loc[0, "COGS_pct_Revenue"] = 150.0
        result = m.validate_metric_ranges(df)
        flags = result.iloc[0]["_plausibility_flags"]
        assert ";" in flags

    def test_nan_values_not_flagged(self):
        df = self._clean_row()
        df.loc[0, "Gross_Margin_pct"] = float("nan")
        result = m.validate_metric_ranges(df)
        # NaN should not be flagged for Gross_Margin_pct
        flags = result.iloc[0]["_plausibility_flags"]
        assert "Gross_Margin_pct" not in flags


# ---------------------------------------------------------------------------
# TestClassifyAnomalyType  (formerly TestClassifyAnomalyTypeDq)
# ---------------------------------------------------------------------------

class TestClassifyAnomalyType:
    def test_non_standalone_outside_range_is_data_issue(self):
        # Gross_Margin_pct=120 is above (80), not standalone → DATA_ISSUE
        result = m.classify_anomaly_type(
            value=120.0, metric="Gross_Margin_pct",
            normal_low=0.0, normal_high=50.0,
            is_standalone=False,
        )
        assert result == "DATA_ISSUE"

    def test_standalone_outside_range_is_accounting_event(self):
        # Gross_Margin_pct=120 is above (80), standalone → ACCOUNTING_EVENT
        result = m.classify_anomaly_type(
            value=120.0, metric="Gross_Margin_pct",
            normal_low=0.0, normal_high=50.0,
            is_standalone=True,
        )
        assert result == "ACCOUNTING_EVENT"

    def test_adjacent_anomalous_is_valid_signal(self):
        result = m.classify_anomaly_type(
            value=30.0, metric="Gross_Margin_pct",
            normal_low=0.0, normal_high=50.0,
            adjacent_periods_anomalous=True,
        )
        assert result == "VALID_SIGNAL"

    def test_peer_confirmed_is_event_driven(self):
        result = m.classify_anomaly_type(
            value=30.0, metric="Gross_Margin_pct",
            normal_low=0.0, normal_high=50.0,
            has_peer_confirmation=True,
        )
        assert result == "EVENT_DRIVEN_BUT_PLAUSIBLE"

    def test_isolated_within_range_is_low_confidence(self):
        result = m.classify_anomaly_type(
            value=30.0, metric="Gross_Margin_pct",
            normal_low=0.0, normal_high=50.0,
        )
        assert result == "LOW_CONFIDENCE_SIGNAL"


# ---------------------------------------------------------------------------
# TestAssignDataConfidence
# ---------------------------------------------------------------------------

class TestAssignDataConfidence:
    def _df(self, gross_margin=25.0, has_plausibility=None, is_standalone=None):
        row = {"DENOM_CIA": "BRASKEM", "DT_REFER": "2023-12-31",
               "Gross_Margin_pct": gross_margin}
        if has_plausibility is not None:
            row["_has_plausibility_issue"] = has_plausibility
            row["_plausibility_flags"] = "Gross_Margin_pct=120.0 outside [-50,80]" if has_plausibility else ""
        if is_standalone is not None:
            row["is_standalone"] = is_standalone
        return pd.DataFrame([row])

    def test_clean_row_gets_high_confidence(self):
        df = self._df(gross_margin=25.0)
        result = m.assign_data_confidence(df)
        assert result.iloc[0]["_row_confidence"] == "HIGH"

    def test_implausible_non_standalone_gets_low(self):
        df = self._df(has_plausibility=True, is_standalone=False)
        result = m.assign_data_confidence(df)
        assert result.iloc[0]["_row_confidence"] == "LOW"

    def test_implausible_standalone_gets_medium(self):
        df = self._df(has_plausibility=True, is_standalone=True)
        result = m.assign_data_confidence(df)
        assert result.iloc[0]["_row_confidence"] == "MEDIUM"


# ---------------------------------------------------------------------------
# TestIsBelowPeer / TestIsAbovePeer
# ---------------------------------------------------------------------------

class TestIsBelowPeer:
    def test_n2_margin_below_peer(self):
        # company_value < peer_value for Gross_Margin_pct → below peer
        f = {
            "pattern": "Peer divergence",
            "metric": "Gross_Margin_pct",
            "company_value": 10.0,
            "peer_value": 30.0,
            "gap_pp": 20.0,
        }
        assert m._is_below_peer(f) == True

    def test_n2_cost_above_peer(self):
        # company_value > peer_value for COGS_pct_Revenue → below peer (worse)
        f = {
            "pattern": "Peer divergence",
            "metric": "COGS_pct_Revenue",
            "company_value": 85.0,
            "peer_value": 65.0,
            "gap_pp": 20.0,
        }
        assert m._is_below_peer(f) == True

    def test_z_score_negative_margin_below_peer(self):
        # z_score=-1.5, Gross_Margin_pct → below peer
        f = {
            "pattern": "Peer divergence",
            "metric": "Gross_Margin_pct",
            "company_value": 10.0,
            "peer_average": 25.0,
            "z_score": -1.5,
        }
        assert m._is_below_peer(f) == True

    def test_non_peer_finding_returns_false(self):
        f = {"pattern": "Margin compression", "metric": "Gross_Margin_pct"}
        assert m._is_below_peer(f) == False


class TestIsAbovePeer:
    def test_n2_margin_above_peer(self):
        f = {
            "pattern": "Peer divergence",
            "metric": "Gross_Margin_pct",
            "company_value": 40.0,
            "peer_value": 20.0,
            "gap_pp": 20.0,
        }
        assert m._is_above_peer(f) == True

    def test_n2_cost_below_peer_is_above(self):
        # company_value < peer_value for COGS → better (above peer)
        f = {
            "pattern": "Peer divergence",
            "metric": "COGS_pct_Revenue",
            "company_value": 55.0,
            "peer_value": 80.0,
            "gap_pp": 25.0,
        }
        assert m._is_above_peer(f) == True

    def test_non_peer_finding_returns_false(self):
        f = {"pattern": "Cost composition drift", "metric": "COGS_pct_Revenue"}
        assert m._is_above_peer(f) == False


# ---------------------------------------------------------------------------
# TestBuildCompositeSignals
# ---------------------------------------------------------------------------

class TestBuildCompositeSignals:
    def _df(self):
        return pd.DataFrame({
            "DENOM_CIA": ["BRASKEM"],
            "DT_REFER": ["2023-12-31"],
        })

    def test_cost_drift_plus_margin_comp_triggers_structural(self):
        findings = [
            {"company": "BRASKEM", "pattern": "Cost composition drift",
             "metric": "COGS_pct_Revenue", "shift_pp": 8.0,
             "severity": "HIGH", "confidence_score": "HIGH"},
            {"company": "BRASKEM", "pattern": "Margin compression",
             "metric": "Gross_Margin_pct", "annual_change_pp": -5.0,
             "current_level": 15.0, "severity": "HIGH", "confidence_score": "HIGH"},
        ]
        result = m.build_composite_signals(findings, self._df())
        types = [r["composite_signal_type"] for r in result]
        assert "STRUCTURAL_COMPETITIVENESS_ISSUE" in types

    def test_neg_decouple_plus_margin_comp_triggers_neg_leverage(self):
        findings = [
            {"company": "BRASKEM", "pattern": "Revenue-cost decoupling",
             "divergence_pp": 15.0, "revenue_change_pct": 5.0, "cogs_change_pct": 20.0,
             "period": "2023", "severity": "HIGH", "confidence_score": "HIGH"},
            {"company": "BRASKEM", "pattern": "Margin compression",
             "metric": "Gross_Margin_pct", "annual_change_pp": -4.0,
             "current_level": 18.0, "severity": "HIGH", "confidence_score": "HIGH"},
        ]
        result = m.build_composite_signals(findings, self._df())
        types = [r["composite_signal_type"] for r in result]
        assert "NEGATIVE_OPERATING_LEVERAGE" in types

    def test_isolated_anomaly_no_trend_triggers_non_recurring(self):
        # LOW_CONFIDENCE_SIGNAL is the current DQ taxonomy for isolated anomalies
        findings = [
            {"company": "BRASKEM", "pattern": "Statistical anomaly",
             "anomaly_type": "LOW_CONFIDENCE_SIGNAL", "period": "2023-09-30",
             "severity": "HIGH", "confidence_score": "MEDIUM"},
        ]
        result = m.build_composite_signals(findings, self._df())
        types = [r["composite_signal_type"] for r in result]
        assert "NON_RECURRING_EVENT" in types

    def test_peers_above_stable_margins_triggers_outperformance(self):
        findings = [
            {"company": "BRASKEM", "pattern": "Peer divergence",
             "metric": "Gross_Margin_pct",
             "company_value": 40.0, "peer_value": 20.0,
             "gap_pp": 20.0, "severity": "HIGH", "confidence_score": "HIGH"},
        ]
        result = m.build_composite_signals(findings, self._df())
        types = [r["composite_signal_type"] for r in result]
        assert "RELATIVE_OUTPERFORMANCE" in types

    def test_margin_exp_plus_yoy_better_triggers_recovery(self):
        findings = [
            {"company": "BRASKEM", "pattern": "Margin expansion",
             "metric": "Gross_Margin_pct", "annual_change_pp": 4.0,
             "current_level": 25.0, "severity": "MEDIUM", "confidence_score": "MEDIUM"},
            {"company": "BRASKEM", "pattern": "YoY quarter comparison",
             "yoy_change_pp": 20.0, "period": "Q3 2023",
             "severity": "MEDIUM", "confidence_score": "MEDIUM"},
        ]
        result = m.build_composite_signals(findings, self._df())
        types = [r["composite_signal_type"] for r in result]
        assert "RECOVERY_SIGNAL" in types

    def test_no_findings_returns_empty(self):
        result = m.build_composite_signals([], self._df())
        assert result == []

    def test_composite_signal_has_required_fields(self):
        findings = [
            {"company": "BRASKEM", "pattern": "Cost composition drift",
             "metric": "COGS_pct_Revenue", "shift_pp": 8.0,
             "severity": "HIGH", "confidence_score": "HIGH"},
            {"company": "BRASKEM", "pattern": "Margin compression",
             "metric": "Gross_Margin_pct", "annual_change_pp": -5.0,
             "current_level": 15.0, "severity": "HIGH", "confidence_score": "HIGH"},
        ]
        result = m.build_composite_signals(findings, self._df())
        assert len(result) > 0
        required = {
            "company", "period", "analysis_window", "composite_signal_type",
            "severity", "confidence", "supporting_signals", "signal_count",
            "explanation", "recommended_investigation_angle",
        }
        for sig in result:
            for key in required:
                assert key in sig, f"Missing key '{key}' in {sig}"


# ---------------------------------------------------------------------------
# TestScoreCompanyRisk
# ---------------------------------------------------------------------------

class TestScoreCompanyRisk:
    def _df(self, company="BRASKEM"):
        return pd.DataFrame({
            "DENOM_CIA": [company] * 6,
            "DT_REFER": [f"2022-Q{i+1}" for i in range(6)],
            "EBIT_Margin_pct": [-5.0, -3.0, -8.0, -6.0, -10.0, -4.0],
            "COGS_pct_Revenue": [92.0, 91.0, 93.0, 95.0, 94.0, 90.0],
        })

    def test_many_signals_gets_high_priority(self):
        findings = [
            {"company": "BRASKEM", "pattern": "Margin compression",
             "annual_change_pp": -8.0, "severity": "HIGH", "confidence_score": "HIGH"},
            {"company": "BRASKEM", "pattern": "Cost composition drift",
             "shift_pp": 10.0, "severity": "HIGH", "confidence_score": "HIGH"},
            {"company": "BRASKEM", "pattern": "Peer divergence",
             "metric": "Gross_Margin_pct", "company_value": 5.0, "peer_value": 30.0,
             "gap_pp": 25.0, "severity": "HIGH", "confidence_score": "HIGH"},
            {"company": "BRASKEM", "pattern": "Revenue-cost decoupling",
             "divergence_pp": 20.0, "revenue_change_pct": 5.0, "cogs_change_pct": 25.0,
             "period": "2022", "severity": "HIGH", "confidence_score": "HIGH"},
        ]
        result = m.score_company_risk("BRASKEM", findings, [], self._df())
        assert result["priority"] in ("HIGH", "CRITICAL")

    def test_no_findings_gets_low_priority(self):
        result = m.score_company_risk("BRASKEM", [], [], pd.DataFrame())
        assert result["priority"] == "LOW"

    def test_score_breakdown_has_five_dimensions(self):
        result = m.score_company_risk("BRASKEM", [], [], pd.DataFrame())
        dims = set(result["score_breakdown"].keys())
        assert dims == {"magnitude", "persistence", "confirmation", "peer_gap", "data_confidence"}

    def test_low_confidence_findings_penalize_data_confidence(self):
        findings = [
            {"company": "BRASKEM", "pattern": "Statistical anomaly",
             "confidence_score": "LOW", "severity": "HIGH"},
            {"company": "BRASKEM", "pattern": "Statistical anomaly",
             "confidence_score": "LOW", "severity": "HIGH"},
        ]
        score = m._score_data_confidence(findings)
        assert score < 10.0


# ---------------------------------------------------------------------------
# TestScoreComponentFunctions
# ---------------------------------------------------------------------------

class TestScoreComponentFunctions:
    def test_magnitude_from_margin_compression(self):
        # annual_change_pp=-8 → score = min(20, 8*2) = 16
        findings = [
            {"pattern": "Margin compression", "annual_change_pp": -8.0,
             "severity": "HIGH", "confidence_score": "HIGH"},
        ]
        result = m._score_magnitude(findings)
        assert abs(result - 16.0) < 0.01

    def test_confirmation_increases_with_signal_types(self):
        # 3 distinct negative signal types → _score_confirmation returns 15
        findings = [
            {"pattern": "Margin compression", "annual_change_pp": -5.0,
             "severity": "HIGH", "confidence_score": "HIGH"},
            {"pattern": "Cost composition drift", "shift_pp": 6.0,
             "severity": "HIGH", "confidence_score": "HIGH"},
            {"pattern": "Revenue-cost decoupling", "divergence_pp": 15.0,
             "revenue_change_pct": 5.0, "cogs_change_pct": 20.0, "period": "2023",
             "severity": "HIGH", "confidence_score": "HIGH"},
        ]
        result = m._score_confirmation(findings)
        assert result == 15

    def test_peer_gap_scores_from_gap_pp(self):
        # gap_pp=25, _is_below_peer=True (margin, company_value < peer_value)
        # expected = min(20, 25*0.8) = min(20, 20) = 20
        findings = [
            {"pattern": "Peer divergence", "metric": "Gross_Margin_pct",
             "company_value": 5.0, "peer_value": 30.0,
             "gap_pp": 25.0, "severity": "HIGH", "confidence_score": "HIGH"},
        ]
        result = m._score_peer_gap(findings)
        assert abs(result - 20.0) < 0.01


# ---------------------------------------------------------------------------
# TestEnrichFindingsWithDq
# ---------------------------------------------------------------------------

class TestEnrichFindingsWithDq:
    """Tests for _enrich_findings_with_dq — the core DQ wiring function."""

    def _make_df(self, company, dt_refer, gross_margin, is_standalone=True):
        """Build a minimal df that has already been through validate/assign steps."""
        df = pd.DataFrame([{
            'DENOM_CIA': company,
            'DT_REFER': dt_refer,
            'Gross_Margin_pct': gross_margin,
            'is_standalone': is_standalone,
        }])
        return m.assign_data_confidence(m.validate_metric_ranges(df))

    def test_implausible_non_standalone_gets_data_issue(self):
        # Gross_Margin_pct=-200 is outside [-50, 80]; not standalone → DATA_ISSUE
        df = self._make_df('A', '2022-06-30', -200.0, is_standalone=False)
        findings = [{'company': 'A', 'metric': 'Gross_Margin_pct', 'pattern': 'Statistical anomaly',
                     'period': '2022-06-30', 'value': -200.0, 'confidence_score': 'HIGH'}]
        m._enrich_findings_with_dq(findings, df)
        assert findings[0]['anomaly_type'] == 'DATA_ISSUE'

    def test_data_issue_downgrades_confidence_score(self):
        # DATA_ISSUE finding should have confidence_score forced to LOW (by _enrich directly)
        df = self._make_df('A', '2022-06-30', -200.0, is_standalone=False)
        findings = [{'company': 'A', 'metric': 'Gross_Margin_pct', 'pattern': 'Statistical anomaly',
                     'period': '2022-06-30', 'value': -200.0, 'confidence_score': 'HIGH'}]
        m._enrich_findings_with_dq(findings, df)
        assert findings[0]['confidence_score'] == 'LOW'

    def test_implausible_standalone_gets_accounting_event(self):
        # Gross_Margin_pct=-200 outside range; standalone → ACCOUNTING_EVENT
        df = self._make_df('A', '2022-06-30', -200.0, is_standalone=True)
        findings = [{'company': 'A', 'metric': 'Gross_Margin_pct', 'pattern': 'Statistical anomaly',
                     'period': '2022-06-30', 'value': -200.0, 'confidence_score': 'HIGH'}]
        m._enrich_findings_with_dq(findings, df)
        assert findings[0]['anomaly_type'] == 'ACCOUNTING_EVENT'

    def test_peer_confirmed_gets_event_driven(self):
        # Two companies with findings on the same metric in the same year → peer confirmation
        df_a = self._make_df('A', '2022-06-30', -200.0, is_standalone=True)
        df_b = self._make_df('B', '2022-06-30', -200.0, is_standalone=True)
        df = pd.concat([df_a, df_b], ignore_index=True)
        findings = [
            {'company': 'A', 'metric': 'Gross_Margin_pct', 'pattern': 'Statistical anomaly',
             'period': '2022-06-30', 'value': -200.0, 'confidence_score': 'HIGH'},
            {'company': 'B', 'metric': 'Gross_Margin_pct', 'pattern': 'Statistical anomaly',
             'period': '2022-06-30', 'value': -200.0, 'confidence_score': 'HIGH'},
        ]
        m._enrich_findings_with_dq(findings, df)
        assert findings[0]['anomaly_type'] == 'EVENT_DRIVEN_BUT_PLAUSIBLE'

    def test_adjacent_anomalous_gets_valid_signal(self):
        # Two findings for same company+metric within 1 quarter → adjacent_periods_anomalous
        # Both are outside plausibility range and standalone → without adjacency = ACCOUNTING_EVENT,
        # but adjacency rule fires first → VALID_SIGNAL
        df = self._make_df('A', '2022-06-30', -200.0, is_standalone=True)
        findings = [
            {'company': 'A', 'metric': 'Gross_Margin_pct', 'pattern': 'Statistical anomaly',
             'period': '2022-03-31', 'value': -200.0, 'confidence_score': 'MEDIUM'},
            {'company': 'A', 'metric': 'Gross_Margin_pct', 'pattern': 'Statistical anomaly',
             'period': '2022-06-30', 'value': -200.0, 'confidence_score': 'MEDIUM'},
        ]
        m._enrich_findings_with_dq(findings, df)
        june = next(f for f in findings if f['period'] == '2022-06-30')
        # Adjacent period (March) also has a finding → VALID_SIGNAL
        assert june['anomaly_type'] == 'VALID_SIGNAL'

    def test_all_findings_get_confidence_reason(self):
        # Every enriched finding must have a non-empty confidence_reason
        df = self._make_df('A', '2022-06-30', 30.0)  # clean data
        findings = [{'company': 'A', 'metric': 'Gross_Margin_pct', 'pattern': 'Statistical anomaly',
                     'period': '2022-06-30', 'value': 30.0, 'confidence_score': 'MEDIUM'}]
        m._enrich_findings_with_dq(findings, df)
        assert 'confidence_reason' in findings[0]
        assert findings[0]['confidence_reason'] != ''

    def test_non_period_finding_gets_valid_signal_on_clean_data(self):
        # Trend finding (no period field) on a company with clean data → VALID_SIGNAL
        df = self._make_df('A', '2022-12-31', 30.0)
        findings = [{'company': 'A', 'metric': 'Gross_Margin_pct', 'pattern': 'Margin compression',
                     'annual_change_pp': -3.0, 'confidence_score': 'MEDIUM'}]
        m._enrich_findings_with_dq(findings, df)
        assert findings[0]['anomaly_type'] == 'VALID_SIGNAL'


# ---------------------------------------------------------------------------
# TestNormalizeFindings
# ---------------------------------------------------------------------------

class TestNormalizeFindings:
    """Tests for normalize_findings — the normalization pre-pass for composite signals."""

    def test_summary_findings_excluded(self):
        findings = [
            {"company": "A", "pattern": "Margin compression", "severity": "HIGH",
             "confidence_score": "HIGH"},
            {"company": "A", "pattern": "Company Narrative", "severity": "SUMMARY",
             "confidence_score": "SUMMARY"},
        ]
        result = m.normalize_findings(findings)
        assert len(result) == 1
        assert result[0]["pattern"] == "Margin compression"

    def test_company_narrative_excluded(self):
        findings = [
            {"company": "A", "pattern": "Company Narrative", "severity": "HIGH",
             "confidence_score": "HIGH"},
            {"company": "A", "pattern": "Cost composition drift", "severity": "HIGH",
             "confidence_score": "HIGH", "shift_pp": 5.0},
        ]
        result = m.normalize_findings(findings)
        assert len(result) == 1
        assert result[0]["pattern"] == "Cost composition drift"

    def test_legacy_anomaly_type_migrated(self):
        # Old pipeline strings should be mapped to current DQ taxonomy
        findings = [
            {"company": "A", "pattern": "Statistical anomaly", "severity": "HIGH",
             "anomaly_type": "likely_one_time_event", "confidence_score": "MEDIUM"},
            {"company": "A", "pattern": "Statistical anomaly", "severity": "HIGH",
             "anomaly_type": "likely_structural_shift", "confidence_score": "HIGH"},
            {"company": "A", "pattern": "Statistical anomaly", "severity": "HIGH",
             "anomaly_type": "likely_data_artifact", "confidence_score": "LOW"},
        ]
        result = m.normalize_findings(findings)
        assert result[0]["anomaly_type"] == "LOW_CONFIDENCE_SIGNAL"
        assert result[1]["anomaly_type"] == "VALID_SIGNAL"
        assert result[2]["anomaly_type"] == "DATA_ISSUE"

    def test_original_dicts_not_mutated(self):
        findings = [
            {"company": "A", "pattern": "Statistical anomaly", "severity": "HIGH",
             "anomaly_type": "likely_one_time_event", "confidence_score": "MEDIUM"},
        ]
        m.normalize_findings(findings)
        # Original dict should be untouched
        assert findings[0]["anomaly_type"] == "likely_one_time_event"

    def test_current_taxonomy_strings_unchanged(self):
        findings = [
            {"company": "A", "pattern": "Statistical anomaly", "severity": "HIGH",
             "anomaly_type": "LOW_CONFIDENCE_SIGNAL", "confidence_score": "MEDIUM"},
        ]
        result = m.normalize_findings(findings)
        assert result[0]["anomaly_type"] == "LOW_CONFIDENCE_SIGNAL"


# ---------------------------------------------------------------------------
# TestExplainCompositeSignal
# ---------------------------------------------------------------------------

class TestExplainCompositeSignal:
    """Tests for explain_composite_signal — the explanation factory."""

    def test_structural_explanation_includes_shift_pp(self):
        findings = [
            {"pattern": "Cost composition drift", "shift_pp": 12.5},
            {"pattern": "Margin compression", "annual_change_pp": -4.0, "current_level": 10.0},
        ]
        explanation, angle = m.explain_composite_signal(
            "STRUCTURAL_COMPETITIVENESS_ISSUE", "BRASKEM", findings
        )
        assert "12.5" in explanation
        assert "BRASKEM" in explanation
        assert len(angle) > 0

    def test_sector_cycle_uses_sector_context(self):
        findings = [{"pattern": "Margin compression", "annual_change_pp": -3.0}]
        ctx = {"peers_with_compression": 3, "n_peers": 4}
        explanation, _ = m.explain_composite_signal(
            "SECTOR_CYCLE_PRESSURE", "GERDAU", findings, sector_context=ctx
        )
        assert "3" in explanation
        assert "GERDAU" in explanation

    def test_non_recurring_includes_period(self):
        findings = [
            {"pattern": "Statistical anomaly", "period": "2022-06-30",
             "anomaly_type": "LOW_CONFIDENCE_SIGNAL"},
        ]
        explanation, _ = m.explain_composite_signal(
            "NON_RECURRING_EVENT", "UNIPAR", findings
        )
        assert "2022-06-30" in explanation
        assert "UNIPAR" in explanation

    def test_unknown_type_returns_fallback(self):
        explanation, angle = m.explain_composite_signal(
            "UNKNOWN_SIGNAL_TYPE", "VALE", []
        )
        assert "VALE" in explanation
        assert len(angle) > 0

    def test_returns_tuple_of_two_strings(self):
        result = m.explain_composite_signal("RECOVERY_SIGNAL", "SUZANO", [
            {"pattern": "Margin expansion", "annual_change_pp": 3.0},
        ])
        assert isinstance(result, tuple)
        assert len(result) == 2
        assert all(isinstance(s, str) for s in result)


# ---------------------------------------------------------------------------
# Additional TestBuildCompositeSignals tests
# ---------------------------------------------------------------------------

class TestBuildCompositeSignalsExtended:
    def _df(self):
        return pd.DataFrame({
            "DENOM_CIA": ["BRASKEM"],
            "DT_REFER": ["2023-12-31"],
        })

    def test_analysis_window_field_present(self):
        findings = [
            {"company": "BRASKEM", "pattern": "Cost composition drift",
             "metric": "COGS_pct_Revenue", "shift_pp": 8.0,
             "severity": "HIGH", "confidence_score": "HIGH"},
            {"company": "BRASKEM", "pattern": "Margin compression",
             "metric": "Gross_Margin_pct", "annual_change_pp": -5.0,
             "current_level": 15.0, "severity": "HIGH", "confidence_score": "HIGH"},
        ]
        result = m.build_composite_signals(findings, self._df())
        assert len(result) > 0
        for sig in result:
            assert "analysis_window" in sig
            assert sig["analysis_window"] != ""

    def test_cost_inflation_pressure_triggers(self):
        # cost_drift_pos + neg_decouple, but NO margin compression → COST_INFLATION_PRESSURE
        findings = [
            {"company": "BRASKEM", "pattern": "Cost composition drift",
             "metric": "COGS_pct_Revenue", "shift_pp": 6.0,
             "severity": "MEDIUM", "confidence_score": "MEDIUM"},
            {"company": "BRASKEM", "pattern": "Revenue-cost decoupling",
             "divergence_pp": 12.0, "revenue_change_pct": 5.0, "cogs_change_pct": 18.0,
             "period": "2023", "severity": "MEDIUM", "confidence_score": "MEDIUM"},
        ]
        result = m.build_composite_signals(findings, self._df())
        types = [r["composite_signal_type"] for r in result]
        assert "COST_INFLATION_PRESSURE" in types

    def test_event_driven_anomaly_also_triggers_non_recurring(self):
        # EVENT_DRIVEN_BUT_PLAUSIBLE is also in the anomalies_ot bucket
        findings = [
            {"company": "BRASKEM", "pattern": "Statistical anomaly",
             "anomaly_type": "EVENT_DRIVEN_BUT_PLAUSIBLE", "period": "2022-06-30",
             "severity": "HIGH", "confidence_score": "MEDIUM"},
        ]
        result = m.build_composite_signals(findings, self._df())
        types = [r["composite_signal_type"] for r in result]
        assert "NON_RECURRING_EVENT" in types

    def test_legacy_anomaly_type_triggers_non_recurring(self):
        # normalize_findings should map old strings before rules evaluate
        findings = [
            {"company": "BRASKEM", "pattern": "Statistical anomaly",
             "anomaly_type": "likely_one_time_event", "period": "2023-09-30",
             "severity": "HIGH", "confidence_score": "MEDIUM"},
        ]
        result = m.build_composite_signals(findings, self._df())
        types = [r["composite_signal_type"] for r in result]
        assert "NON_RECURRING_EVENT" in types

    def test_low_confidence_findings_downgrade_composite_confidence(self):
        # ALL supporting findings have confidence_score='LOW' → composite confidence='LOW'
        findings = [
            {"company": "BRASKEM", "pattern": "Cost composition drift",
             "metric": "COGS_pct_Revenue", "shift_pp": 8.0,
             "severity": "HIGH", "confidence_score": "LOW"},
            {"company": "BRASKEM", "pattern": "Margin compression",
             "metric": "Gross_Margin_pct", "annual_change_pp": -5.0,
             "current_level": 15.0, "severity": "HIGH", "confidence_score": "LOW"},
        ]
        result = m.build_composite_signals(findings, self._df())
        structural = [r for r in result if r["composite_signal_type"] == "STRUCTURAL_COMPETITIVENESS_ISSUE"]
        assert len(structural) == 1
        assert structural[0]["confidence"] == "LOW"

    def test_mixed_confidence_caps_at_medium(self):
        # Majority LOW → base HIGH capped to MEDIUM
        findings = [
            {"company": "BRASKEM", "pattern": "Cost composition drift",
             "metric": "COGS_pct_Revenue", "shift_pp": 8.0,
             "severity": "HIGH", "confidence_score": "LOW"},
            {"company": "BRASKEM", "pattern": "Cost composition drift",
             "metric": "SGA_pct_Revenue", "shift_pp": 4.0,
             "severity": "HIGH", "confidence_score": "LOW"},
            {"company": "BRASKEM", "pattern": "Margin compression",
             "metric": "Gross_Margin_pct", "annual_change_pp": -5.0,
             "current_level": 15.0, "severity": "HIGH", "confidence_score": "HIGH"},
        ]
        result = m.build_composite_signals(findings, self._df())
        structural = [r for r in result if r["composite_signal_type"] == "STRUCTURAL_COMPETITIVENESS_ISSUE"]
        assert len(structural) == 1
        # 2 of 3 signals are LOW → majority LOW → HIGH capped to MEDIUM
        assert structural[0]["confidence"] == "MEDIUM"


# ---------------------------------------------------------------------------
# TestComputeCompositeConfidence
# ---------------------------------------------------------------------------

class TestComputeCompositeConfidence:
    def test_all_low_returns_low(self):
        findings = [{"confidence_score": "LOW"}, {"confidence_score": "LOW"}]
        assert m._compute_composite_confidence("HIGH", findings) == "LOW"

    def test_majority_low_caps_high_to_medium(self):
        findings = [{"confidence_score": "LOW"}, {"confidence_score": "LOW"},
                    {"confidence_score": "HIGH"}]
        assert m._compute_composite_confidence("HIGH", findings) == "MEDIUM"

    def test_majority_low_keeps_medium(self):
        findings = [{"confidence_score": "LOW"}, {"confidence_score": "LOW"},
                    {"confidence_score": "HIGH"}]
        assert m._compute_composite_confidence("MEDIUM", findings) == "MEDIUM"

    def test_minority_low_keeps_base_confidence(self):
        findings = [{"confidence_score": "LOW"}, {"confidence_score": "HIGH"},
                    {"confidence_score": "HIGH"}]
        assert m._compute_composite_confidence("HIGH", findings) == "HIGH"

    def test_no_findings_returns_base(self):
        assert m._compute_composite_confidence("HIGH", []) == "HIGH"
