"""
Tests for scripts/01_download_and_parse.py

Covers:
- filter_companies   — pure filtering logic (incl. exclude param)
- read_cvm_zip       — ZIP parsing (using in-memory ZIPs)
- build_ebitda_analysis — derived metric computation (file I/O mocked)
                          now returns (pivot, quality_stats) tuple
"""

import io
import zipfile
import pandas as pd
import pytest
from unittest.mock import patch

from conftest import load_script

m = load_script("download_and_parse", "01_download_and_parse.py")


# ---------------------------------------------------------------------------
# filter_companies
# ---------------------------------------------------------------------------

class TestFilterCompanies:
    def test_matches_single_company(self):
        df = pd.DataFrame({"DENOM_CIA": ["BRASKEM S.A.", "OTHER CO"]})
        result = m.filter_companies(df, {"BRASKEM": "Braskem S.A."})
        assert list(result["DENOM_CIA"]) == ["BRASKEM S.A."]

    def test_case_insensitive(self):
        df = pd.DataFrame({"DENOM_CIA": ["braskem s.a."]})
        result = m.filter_companies(df, {"BRASKEM": "Braskem S.A."})
        assert len(result) == 1

    def test_matches_multiple_companies(self):
        df = pd.DataFrame({"DENOM_CIA": ["BRASKEM S.A.", "UNIPAR CARBOCLORO", "OTHER"]})
        result = m.filter_companies(df, {"BRASKEM": "X", "UNIPAR": "Y"})
        assert len(result) == 2

    def test_no_match_returns_empty(self):
        df = pd.DataFrame({"DENOM_CIA": ["OTHER CO", "ANOTHER CO"]})
        result = m.filter_companies(df, {"BRASKEM": "Braskem S.A."})
        assert result.empty

    def test_empty_dataframe_returns_empty(self):
        result = m.filter_companies(pd.DataFrame(), {"BRASKEM": "X"})
        assert result.empty

    def test_missing_denom_cia_column_returns_empty(self):
        df = pd.DataFrame({"OTHER_COL": ["BRASKEM"]})
        result = m.filter_companies(df, {"BRASKEM": "X"})
        assert result.empty

    def test_returns_copy_not_view(self):
        df = pd.DataFrame({"DENOM_CIA": ["BRASKEM S.A."]})
        result = m.filter_companies(df, {"BRASKEM": "X"})
        result["DENOM_CIA"] = "MODIFIED"
        assert df.iloc[0]["DENOM_CIA"] == "BRASKEM S.A."

    def test_exclude_removes_holding_company(self):
        df = pd.DataFrame({
            "DENOM_CIA": ["SUZANO S.A.", "SUZANO HOLDING S.A.", "OTHER"]
        })
        result = m.filter_companies(df, {"SUZANO": "X"}, exclude=["SUZANO HOLDING"])
        assert len(result) == 1
        assert result.iloc[0]["DENOM_CIA"] == "SUZANO S.A."

    def test_exclude_none_behaves_as_before(self):
        df = pd.DataFrame({"DENOM_CIA": ["SUZANO S.A.", "SUZANO HOLDING S.A."]})
        result = m.filter_companies(df, {"SUZANO": "X"}, exclude=None)
        assert len(result) == 2

    def test_exclude_multiple_fragments(self):
        df = pd.DataFrame({
            "DENOM_CIA": [
                "SUZANO S.A.",
                "SUZANO HOLDING S.A.",
                "GERDAU S.A.",
                "METALURGICA GERDAU S.A.",
            ]
        })
        result = m.filter_companies(
            df,
            {"SUZANO": "X", "GERDAU": "Y"},
            exclude=["SUZANO HOLDING", "METALURGICA GERDAU"],
        )
        assert len(result) == 2
        assert set(result["DENOM_CIA"]) == {"SUZANO S.A.", "GERDAU S.A."}


# ---------------------------------------------------------------------------
# read_cvm_zip
# ---------------------------------------------------------------------------

def _make_zip(tmp_path, files: dict) -> "Path":
    """Write {filename: csv_str} into a real ZIP on disk."""
    zip_path = tmp_path / "test.zip"
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, content in files.items():
            zf.writestr(name, content)
    zip_path.write_bytes(buf.getvalue())
    return zip_path


class TestReadCvmZip:
    def test_reads_matching_csv(self, tmp_path):
        csv = "DENOM_CIA;DT_REFER;VL_CONTA\nBRASKEM;2023-12-31;1000\n"
        zip_path = _make_zip(tmp_path, {"dfp_DRE_con.csv": csv})
        result = m.read_cvm_zip(zip_path, "DRE_con")
        assert len(result) == 1
        assert result.iloc[0]["DENOM_CIA"] == "BRASKEM"

    def test_ignores_non_matching_files(self, tmp_path):
        csv = "COL1;COL2\nA;B\n"
        zip_path = _make_zip(tmp_path, {"other_file.csv": csv})
        result = m.read_cvm_zip(zip_path, "DRE_con")
        assert result.empty

    def test_bad_zip_returns_empty(self, tmp_path):
        bad_zip = tmp_path / "bad.zip"
        bad_zip.write_bytes(b"this is not a zip")
        result = m.read_cvm_zip(bad_zip, "DRE_con")
        assert result.empty

    def test_adds_source_file_column(self, tmp_path):
        csv = "DENOM_CIA;VL_CONTA\nBRASKEM;100\n"
        zip_path = _make_zip(tmp_path, {"data_DRE_con.csv": csv})
        result = m.read_cvm_zip(zip_path, "DRE_con")
        assert "_source_file" in result.columns
        assert "DRE_con" in result.iloc[0]["_source_file"]

    def test_concatenates_multiple_matching_files(self, tmp_path):
        csv = "DENOM_CIA;VL_CONTA\nBRASKEM;100\n"
        zip_path = _make_zip(tmp_path, {
            "file1_DRE_con.csv": csv,
            "file2_DRE_con.csv": csv,
        })
        result = m.read_cvm_zip(zip_path, "DRE_con")
        assert len(result) == 2

    def test_pattern_matching_is_case_insensitive(self, tmp_path):
        csv = "DENOM_CIA;VL_CONTA\nBRASKEM;100\n"
        zip_path = _make_zip(tmp_path, {"data_dre_con.csv": csv})
        result = m.read_cvm_zip(zip_path, "DRE_con")
        assert len(result) == 1


# ---------------------------------------------------------------------------
# build_ebitda_analysis
# ---------------------------------------------------------------------------

def _make_dre_rows(company, date, doc_type, accounts: dict):
    """Build DRE rows in CVM format: one row per account code."""
    rows = []
    for code, value in accounts.items():
        rows.append({
            "DENOM_CIA": company,
            "DT_REFER": date,
            "_doc_type": doc_type,
            "CD_CONTA": code,
            "VL_CONTA": value,
        })
    return rows


class TestBuildEbitdaAnalysis:
    def test_returns_none_when_no_dre_key(self):
        assert m.build_ebitda_analysis({}) is None

    def test_returns_none_when_dre_list_is_empty(self):
        assert m.build_ebitda_analysis({"dre": []}) is None

    @patch("json.dump")
    @patch("pandas.DataFrame.to_csv")
    def test_returns_tuple_with_quality_stats(self, _mock_csv, _mock_json):
        rows = _make_dre_rows("BRASKEM", "2023-12-31", "DFP", {"3.01": 1000.0})
        result = m.build_ebitda_analysis({"dre": [pd.DataFrame(rows)]})
        assert isinstance(result, tuple)
        assert len(result) == 2
        pivot, quality_stats = result
        assert isinstance(quality_stats, dict)
        assert "rows_raw" in quality_stats
        assert "duplicates_removed" in quality_stats

    @patch("json.dump")
    @patch("pandas.DataFrame.to_csv")
    def test_computes_gross_margin(self, _mock_csv, _mock_json):
        # Revenue 1000, Gross 300 → gross margin 30%
        rows = _make_dre_rows("BRASKEM", "2023-12-31", "DFP", {
            "3.01": 1000.0,
            "3.02": -700.0,
            "3.03": 300.0,
        })
        pivot, _ = m.build_ebitda_analysis({"dre": [pd.DataFrame(rows)]})
        assert "Gross_Margin_pct" in pivot.columns
        assert abs(pivot["Gross_Margin_pct"].iloc[0] - 30.0) < 0.1

    @patch("json.dump")
    @patch("pandas.DataFrame.to_csv")
    def test_computes_ebit_margin(self, _mock_csv, _mock_json):
        # Revenue 1000, EBIT 200 → 20%
        rows = _make_dre_rows("BRASKEM", "2023-12-31", "DFP", {
            "3.01": 1000.0,
            "3.05": 200.0,
        })
        pivot, _ = m.build_ebitda_analysis({"dre": [pd.DataFrame(rows)]})
        assert "EBIT_Margin_pct" in pivot.columns
        assert abs(pivot["EBIT_Margin_pct"].iloc[0] - 20.0) < 0.1

    @patch("json.dump")
    @patch("pandas.DataFrame.to_csv")
    def test_computes_cogs_pct_revenue(self, _mock_csv, _mock_json):
        # COGS -700 / Revenue 1000 → -70%
        rows = _make_dre_rows("BRASKEM", "2023-12-31", "DFP", {
            "3.01": 1000.0,
            "3.02": -700.0,
        })
        pivot, _ = m.build_ebitda_analysis({"dre": [pd.DataFrame(rows)]})
        assert "COGS_pct_Revenue" in pivot.columns
        assert abs(pivot["COGS_pct_Revenue"].iloc[0] - 70.0) < 0.1

    @patch("json.dump")
    @patch("pandas.DataFrame.to_csv")
    def test_result_sorted_by_company_and_date(self, _mock_csv, _mock_json):
        rows = (
            _make_dre_rows("UNIPAR", "2023-12-31", "DFP", {"3.01": 500.0}) +
            _make_dre_rows("BRASKEM", "2023-12-31", "DFP", {"3.01": 1000.0}) +
            _make_dre_rows("BRASKEM", "2022-12-31", "DFP", {"3.01": 900.0})
        )
        pivot, _ = m.build_ebitda_analysis({"dre": [pd.DataFrame(rows)]})
        companies = pivot["DENOM_CIA"].tolist()
        assert companies == sorted(companies)

    @patch("json.dump")
    @patch("pandas.DataFrame.to_csv")
    def test_dfp_takes_priority_over_itr_for_same_period(self, _mock_csv, _mock_json):
        # Same company+period+account in both DFP and ITR — DFP value should win
        dfp_rows = _make_dre_rows("BRASKEM", "2023-12-31", "DFP", {"3.01": 999.0})
        itr_rows = _make_dre_rows("BRASKEM", "2023-12-31", "ITR", {"3.01": 111.0})
        pivot, _ = m.build_ebitda_analysis({"dre": [pd.DataFrame(dfp_rows + itr_rows)]})
        revenue_col = m.DRE_ACCOUNTS["3.01"]
        assert abs(pivot[revenue_col].iloc[0] - 999.0) < 0.1

    @patch("json.dump")
    @patch("pandas.DataFrame.to_csv")
    def test_standalone_itr_preferred_over_ytd_itr(self, _mock_csv, _mock_json):
        # Same period has two ITR rows: YTD (Jan-1 start) and standalone (Apr-1 start)
        # The standalone row's value should be kept.
        ytd_row = {**_make_dre_rows("A", "2023-06-30", "ITR", {"3.01": 50000.0})[0],
                   "DT_INI_EXERC": "2023-01-01"}
        std_row = {**_make_dre_rows("A", "2023-06-30", "ITR", {"3.01": 25000.0})[0],
                   "DT_INI_EXERC": "2023-04-01"}
        pivot, _ = m.build_ebitda_analysis({"dre": [pd.DataFrame([ytd_row, std_row])]})
        revenue_col = m.DRE_ACCOUNTS["3.01"]
        assert abs(pivot[revenue_col].iloc[0] - 25000.0) < 0.1

    @patch("json.dump")
    @patch("pandas.DataFrame.to_csv")
    def test_is_standalone_true_for_non_jan1_start(self, _mock_csv, _mock_json):
        # ITR row with Apr-1 DT_INI_EXERC (standalone quarter) → is_standalone=True
        row = {**_make_dre_rows("A", "2023-06-30", "ITR", {"3.01": 25000.0})[0],
               "DT_INI_EXERC": "2023-04-01"}
        pivot, _ = m.build_ebitda_analysis({"dre": [pd.DataFrame([row])]})
        assert "is_standalone" in pivot.columns
        assert pivot["is_standalone"].iloc[0] == True

    @patch("json.dump")
    @patch("pandas.DataFrame.to_csv")
    def test_is_standalone_false_for_ytd_only_q2(self, _mock_csv, _mock_json):
        # ITR Q2 with Jan-1 DT_INI_EXERC (YTD only, no standalone row) → is_standalone=False
        row = {**_make_dre_rows("A", "2023-06-30", "ITR", {"3.01": 50000.0})[0],
               "DT_INI_EXERC": "2023-01-01"}
        pivot, _ = m.build_ebitda_analysis({"dre": [pd.DataFrame([row])]})
        assert pivot["is_standalone"].iloc[0] == False


# ---------------------------------------------------------------------------
# _convert_itr_ytd_to_standalone
# ---------------------------------------------------------------------------

class TestConvertItrYtdToStandalone:
    """YTD-to-standalone conversion for ITR quarterly rows."""

    @property
    def _col(self):
        return m.DRE_ACCOUNTS["3.01"]  # "Receita de Venda de Bens e/ou Serviços"

    def _row(self, dt_refer, doc_type, value):
        return {"DENOM_CIA": "A", "DT_REFER": dt_refer, "_doc_type": doc_type, self._col: value}

    def test_q1_itr_value_unchanged(self):
        df = pd.DataFrame([self._row("2023-03-31", "ITR", 100.0)])
        result = m._convert_itr_ytd_to_standalone(df)
        assert abs(result[self._col].iloc[0] - 100.0) < 0.01

    def test_q1_itr_is_standalone(self):
        df = pd.DataFrame([self._row("2023-03-31", "ITR", 100.0)])
        result = m._convert_itr_ytd_to_standalone(df)
        assert result["is_standalone"].iloc[0] == True

    def test_q2_standalone_equals_q2_minus_q1(self):
        df = pd.DataFrame([
            self._row("2023-03-31", "ITR", 100.0),
            self._row("2023-06-30", "ITR", 250.0),
        ])
        result = m._convert_itr_ytd_to_standalone(df)
        q2 = result[result["DT_REFER"] == "2023-06-30"]
        assert abs(q2[self._col].iloc[0] - 150.0) < 0.01   # 250 - 100

    def test_q3_uses_original_q2_ytd_not_converted_q2(self):
        df = pd.DataFrame([
            self._row("2023-03-31", "ITR", 100.0),
            self._row("2023-06-30", "ITR", 250.0),
            self._row("2023-09-30", "ITR", 420.0),
        ])
        result = m._convert_itr_ytd_to_standalone(df)
        q3 = result[result["DT_REFER"] == "2023-09-30"]
        # Q3 = 420 - 250 (original Q2 YTD), NOT 420 - 150 (converted Q2)
        assert abs(q3[self._col].iloc[0] - 170.0) < 0.01

    def test_dfp_rows_unchanged(self):
        df = pd.DataFrame([self._row("2023-12-31", "DFP", 1000.0)])
        result = m._convert_itr_ytd_to_standalone(df)
        assert result[self._col].iloc[0] == 1000.0
        assert result["is_standalone"].iloc[0] == True

    def test_q2_without_q1_marked_not_standalone(self):
        df = pd.DataFrame([self._row("2023-06-30", "ITR", 250.0)])
        result = m._convert_itr_ytd_to_standalone(df)
        assert result["is_standalone"].iloc[0] == False

    def test_q3_without_q2_marked_not_standalone(self):
        df = pd.DataFrame([self._row("2023-09-30", "ITR", 420.0)])
        result = m._convert_itr_ytd_to_standalone(df)
        assert result["is_standalone"].iloc[0] == False
