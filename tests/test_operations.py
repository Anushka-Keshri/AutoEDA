"""Phase 3 pytest coverage for cleaning and analysis operations."""

from pathlib import Path

import numpy as np
import pandas as pd

from operations import (
    correlation,
    drop_empty,
    duplicate_report,
    fix_dtypes,
    handle_missing,
    load_csv,
    missing_report,
    normalize_missing,
    outlier_detection,
    remove_duplicates,
    skewness,
    standardize_columns,
    strip_string_values,
)
from report import build_html_report


SAMPLE_PATH = Path(__file__).parent / "sample_messy.csv"


def test_outlier_iqr_flags_100_only() -> None:
    df = pd.DataFrame({"value": [1, 2, 3, 4, 100]})
    original = df.copy(deep=True)

    result = outlier_detection(df, ["value"], {"method": "IQR", "threshold": 1.5})
    row = result.tables[0].loc["value"]

    assert row["outlier_count"] == 1
    assert pd.testing.assert_frame_equal(df, original) is None
    assert result.df is df


def test_zscore_defaults_to_three() -> None:
    df = pd.DataFrame({"value": [1] * 20 + [100]})
    result = outlier_detection(df, ["value"], {"method": "Z-score"})

    row = result.tables[0].loc["value"]
    assert row["threshold"] == 3.0
    assert row["outlier_count"] == 1


def test_perfect_correlation_is_one() -> None:
    df = pd.DataFrame({"a": [1, 2, 3, 4, 5], "b": [2, 4, 6, 8, 10]})
    original = df.copy(deep=True)

    result = correlation(df, ["a", "b"], {"method": "Pearson"})

    assert result.tables[0].loc["a", "b"] == 1.0
    assert len(result.figures) == 1
    assert pd.testing.assert_frame_equal(df, original) is None


def test_correlation_requires_two_numeric_columns() -> None:
    result = correlation(pd.DataFrame({"a": [1, 2, 3]}), ["a"], {"method": "Pearson"})
    assert result.notes == [
        "Not applicable: at least two numeric columns are required"
    ]


def test_duplicate_report_counts_messy_sample_duplicate() -> None:
    df = load_csv(SAMPLE_PATH)
    result = duplicate_report(df, [], {})
    row = result.tables[0].iloc[0]

    assert row["full_row_count"] == 5
    assert row["duplicate_row_count"] == 1


def test_missing_report_counts_fake_missing_after_normalization() -> None:
    df = load_csv(SAMPLE_PATH)
    normalized = normalize_missing(df, [], {})
    result = missing_report(normalized.df, list(normalized.df.columns), {})

    table = result.tables[0]
    assert int(table.loc["Age", "missing_count"]) == 2
    assert int(table.loc["Status", "missing_count"]) == 2
    assert int(table.loc["Notes", "missing_count"]) == 3
    assert pd.testing.assert_frame_equal(normalized.df, normalize_missing(df, [], {}).df) is None


def test_fix_dtypes_preserves_hundred_in_mixed_column() -> None:
    df = load_csv(SAMPLE_PATH)
    normalized = normalize_missing(df, [], {})
    result = fix_dtypes(normalized.df, [], {})

    assert "hundred" in result.df["Mixed Value"].astype(str).tolist()
    assert pd.testing.assert_frame_equal(df, load_csv(SAMPLE_PATH)) is None


def test_skewness_reports_valid_numeric_columns() -> None:
    df = pd.DataFrame({"value": [1, 2, 3, 4, 100]})
    result = skewness(df, ["value"], {})

    row = result.tables[0].loc["value"]
    assert not np.isnan(row["skewness"])
    assert row["interpretation"] == "highly skewed"
    assert pd.testing.assert_frame_equal(df, pd.DataFrame({"value": [1, 2, 3, 4, 100]})) is None


def test_standardize_columns_details_include_renames_only() -> None:
    df = pd.DataFrame({"First Name": ["Ada"], "age": [37]})

    result = standardize_columns(df, [], {})

    assert list(result.tables[0].columns) == ["original_name", "new_name"]
    assert result.tables[0].to_dict("records") == [
        {"original_name": "First Name", "new_name": "first_name"}
    ]
    assert result.log == ["Renamed 1 column name"]


def test_normalize_missing_details_count_per_column() -> None:
    df = pd.DataFrame(
        {
            "a": ["NA", "valid", "?"],
            "b": ["-", "null", ""],
            "c": ["valid", "also valid", "text"],
        }
    )

    result = normalize_missing(df, [], {})

    assert list(result.tables[0].columns) == ["column", "replaced_count"]
    assert result.tables[0].to_dict("records") == [
        {"column": "a", "replaced_count": 2},
        {"column": "b", "replaced_count": 3},
    ]
    assert result.log == ["Replaced 5 fake-missing values"]


def test_strip_string_values_details_count_changed_cells_by_column() -> None:
    df = pd.DataFrame({"name": [" Ada ", "Grace"], "city": [" Paris ", " Rome "]})

    result = strip_string_values(df, [], {"casing": "none"})

    assert list(result.tables[0].columns) == ["column", "changed_cells"]
    assert result.tables[0].to_dict("records") == [
        {"column": "name", "changed_cells": 1},
        {"column": "city", "changed_cells": 2},
    ]
    assert result.log == ["Changed 3 string cells"]


def test_fix_dtypes_details_report_action_and_parse_rate() -> None:
    df = pd.DataFrame(
        {
            "numbers": ["1", "2", "3"],
            "mixed": ["1", "two", "3"],
            "dates": ["2024-01-01", "2024-01-02", "2024-01-03"],
        }
    )

    result = fix_dtypes(df, [], {})
    details = result.tables[0].set_index("column")

    assert list(result.tables[0].columns) == ["column", "action", "parse_rate"]
    assert details.loc["numbers", "action"] == "converted to numeric"
    assert details.loc["numbers", "parse_rate"] == 100.0
    assert details.loc["dates", "action"] == "converted to datetime"
    assert details.loc["mixed", "action"] == "left unchanged: mixed types"
    assert details.loc["mixed", "parse_rate"] < 80.0
    assert result.log == [
        "Converted 1 column to numeric",
        "Converted 1 column to datetime",
        "Left 1 mixed-type column unchanged",
    ]


def test_drop_empty_details_include_removed_column_names_and_row_count() -> None:
    df = pd.DataFrame(
        {
            "kept": [1.0, None, None],
            "empty": [None, None, None],
        }
    )

    result = drop_empty(df, [], {})

    details = result.tables[0]
    assert list(details.columns) == ["dropped_column_names", "dropped_row_count"]
    assert details.loc[0, "dropped_column_names"] == "empty"
    assert details.loc[0, "dropped_row_count"] == 2
    assert result.log == ["Removed 2 fully empty rows", "Removed 1 fully empty column"]


def test_remove_duplicates_details_include_original_positions() -> None:
    df = pd.DataFrame({"value": ["a", "b", "a", "b", "c"]})

    result = remove_duplicates(df, [], {})

    assert list(result.tables[0].columns) == ["original_row_position"]
    assert result.tables[0]["original_row_position"].tolist() == [3, 4]
    assert result.log == ["Removed 2 duplicate rows"]


def test_handle_missing_details_include_action_and_fill_values() -> None:
    df = pd.DataFrame(
        {
            "number": [1.0, None, 3.0, 4.0],
            "category": ["a", None, "b", "b"],
            "sparse": [None, None, None, None],
        }
    )

    result = handle_missing(
        df,
        [],
        {"drop_threshold": 50.0, "strategy": "median_and_mode"},
    )
    details = result.tables[0].set_index("column")

    assert list(result.tables[0].columns) == [
        "column",
        "missing_percentage",
        "action",
        "fill_value",
    ]
    assert details.loc["number", "missing_percentage"] == 25.0
    assert details.loc["number", "action"] == "imputed"
    assert details.loc["number", "fill_value"] == 3.0
    assert details.loc["category", "fill_value"] == "b"
    assert details.loc["sparse", "action"] == "dropped"
    assert result.log[0] == "Dropped 1 column with >=50.0% missing values"


def test_handle_missing_details_mark_id_like_columns_as_skipped() -> None:
    ids = pd.Series(range(1, 21), dtype="Int64")
    ids.iloc[5] = pd.NA
    df = pd.DataFrame(
        {
            "record_id": ids,
            "value": [float(number) if number != 5 else np.nan for number in range(20)],
        }
    )

    result = handle_missing(
        df,
        [],
        {"drop_threshold": 50.0, "strategy": "median_and_mode"},
    )
    details = result.tables[0].set_index("column")

    assert details.loc["record_id", "action"] == "skipped ID-like"
    assert pd.isna(details.loc["record_id", "fill_value"])
    assert result.df["record_id"].isna().sum() == 1


def test_remove_duplicates_notes_when_more_than_twenty_rows_are_removed() -> None:
    df = pd.DataFrame({"value": [1] * 22})

    result = remove_duplicates(df, [], {})

    assert len(result.tables[0]) == 20
    assert result.notes == ["Showing the first 20 of 21 removed row positions."]


def test_cleaning_details_tables_render_in_html_report() -> None:
    df = pd.DataFrame({"First Name": ["Ada", "Ada"]})
    standardized = standardize_columns(df, [], {})
    deduplicated = remove_duplicates(standardized.df, [], {})

    html = build_html_report(
        [standardized, deduplicated],
        df,
        deduplicated.df,
        "Automatic",
        ["standardize_columns", "remove_duplicates"],
        {},
    )

    assert "original_name" in html
    assert "First Name" in html
    assert "new_name" in html
    assert "original_row_position" in html
