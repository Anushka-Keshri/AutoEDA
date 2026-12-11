"""Tests for pipeline ordering, options, and dataframe isolation."""

from pathlib import Path

import pandas as pd
import pytest

from operations import AUTO_PIPELINE, OperationResult
from runner import get_warnings, run_pipeline


def test_custom_selections_run_in_auto_pipeline_order() -> None:
    df = pd.DataFrame({"value": [1, 2, 3], "category": ["a", "b", "a"]})
    selected = ["skewness", "duplicate_report", "summary_statistics"]

    results = run_pipeline(df, selected, {})
    titles = [result.title for result in results]
    selected_titles = {
        "skewness": "Skewness report",
        "duplicate_report": "Duplicate report",
        "summary_statistics": "Summary statistics",
    }

    assert titles == [
        selected_titles[key] for key in AUTO_PIPELINE if key in selected
    ]


def test_missing_report_precedes_imputation_and_sees_original_missing_count() -> None:
    df = pd.DataFrame(
        {
            "number": [1.0, None, 3.0, 4.0],
            "category": ["x", "x", "y", "y"],
        }
    )

    results = run_pipeline(
        df,
        ["handle_missing", "missing_report"],
        {
            "handle_missing": {
                "drop_threshold": 75.0,
                "strategy": "median_and_mode",
            }
        },
    )

    report = next(result for result in results if result.title == "Missing-value report")
    assert int(report.tables[0].loc["number", "missing_count"]) == 1
    cleaned = results[-1].df
    assert cleaned["number"].isna().sum() == 0


def test_full_pipeline_does_not_modify_original_dataframe() -> None:
    sample_path = Path(__file__).parent / "sample_messy.csv"
    df = pd.read_csv(sample_path)
    original = df.copy(deep=True)

    results = run_pipeline(df, AUTO_PIPELINE, {})

    pd.testing.assert_frame_equal(df, original)
    assert results
    assert all(isinstance(result, OperationResult) for result in results)


def test_automatic_pipeline_analyzes_all_columns() -> None:
    df = pd.DataFrame(
        {
            "sales": [10, 20, 30, 40, 50],
            "units": [1, 2, 3, 4, 5],
            "region": ["north", "south", "north", "east", "west"],
            "segment": ["retail", "business", "retail", "online", "business"],
        }
    )

    results = run_pipeline(
        df,
        AUTO_PIPELINE,
        {"columns": list(df.columns)},
    )
    by_title = {result.title: result for result in results}

    assert by_title["Summary statistics"].tables
    assert by_title["Distributions"].figures
    assert by_title["Correlation heatmap"].tables
    assert not any(
        note.startswith("Not applicable: no columns")
        for result in results
        for note in result.notes
    )


def test_unknown_operation_key_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown operation key.*not_an_operation"):
        run_pipeline(pd.DataFrame({"a": [1]}), ["not_an_operation"], {})


def test_empty_selection_returns_empty_list() -> None:
    assert run_pipeline(pd.DataFrame({"a": [1]}), [], {}) == []


def test_get_warnings_recommends_token_normalization_for_imputation() -> None:
    assert get_warnings(["handle_missing"]) == [
        "Missing-value imputation is selected without fake-missing token normalization. "
        "Run Normalize fake missing values first for more accurate results."
    ]
    assert get_warnings(["normalize_missing", "handle_missing"]) == []
