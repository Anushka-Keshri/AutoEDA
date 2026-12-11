"""Tests for standalone report generation."""

import pandas as pd
import plotly.graph_objects as go

from operations import OperationResult
from report import build_html_report, cleaned_csv_bytes


def test_report_is_standalone_html_and_has_required_sections() -> None:
    df = pd.DataFrame({"value": [1, 2, 3]})
    result = OperationResult(
        df=df,
        title="Distribution",
        tables=[pd.DataFrame({"count": [3]})],
        figures=[go.Figure(go.Histogram(x=[1, 2, 3]))],
        log=["No changes"],
        notes=[],
    )

    html = build_html_report(
        [result],
        df,
        df,
        "Custom",
        ["distributions"],
        {"distributions": {"bins": 5}},
    )

    assert isinstance(html, str)
    assert html.startswith("<!DOCTYPE html>")
    assert "Run details" in html
    assert "Overview" in html
    assert "Cleaning" in html
    assert "Custom" in html
    assert "Distributions" in html
    assert "bins: 5" in html


def test_plotly_javascript_is_embedded_once_for_multiple_figures() -> None:
    df = pd.DataFrame({"value": [1, 2, 3]})
    result = OperationResult(
        df=df,
        title="Charts",
        tables=[],
        figures=[
            go.Figure(go.Histogram(x=[1, 2, 3])),
            go.Figure(go.Bar(x=["a"], y=[1])),
        ],
        log=[],
        notes=[],
    )

    html = build_html_report([result], df, df, "Automatic", ["distributions"], {})

    assert html.count("plotly.js v") == 1


def test_empty_results_and_empty_dataframes_render() -> None:
    empty = pd.DataFrame()
    html = build_html_report([], empty, empty, "Automatic", [], {})

    assert html.startswith("<!DOCTYPE html>")
    assert "No operations were selected." in html
    assert "No cleaning logs." in html
    assert "No operations were skipped." in html


def test_report_groups_not_applicable_results_and_shows_logs_once() -> None:
    original = pd.DataFrame({"value": [1, 2, 3]})
    cleaned = original.iloc[:2].copy()
    skipped = OperationResult(
        df=cleaned,
        title="Correlation heatmap",
        tables=[],
        figures=[],
        log=[],
        notes=["Not applicable: at least two numeric columns are required"],
    )
    cleaning = OperationResult(
        df=cleaned,
        title="Remove duplicate rows",
        tables=[],
        figures=[],
        log=["Removed 1 duplicate rows"],
        notes=[],
    )

    html = build_html_report(
        [cleaning, skipped],
        original,
        cleaned,
        "Custom",
        ["remove_duplicates", "correlation"],
        {},
    )

    assert "Removed 1 duplicate row" in html
    assert html.count("Removed 1 duplicate row") == 1
    assert "1 duplicate row" in html
    assert "<strong>Correlation heatmap:</strong>" in html
    assert "at least two numeric columns are required" in html
    assert "Not applicable:" not in html


def test_report_options_are_one_line_and_defaultless_operations_say_defaults() -> None:
    df = pd.DataFrame({"value": [1, 2]})

    html = build_html_report(
        [],
        df,
        df,
        "Automatic",
        ["outlier_detection", "standardize_columns"],
        {"outlier_detection": {"method": "IQR", "threshold": 1.5}},
    )

    assert "<strong>Outlier detection</strong> &mdash; method: IQR, threshold: 1.5" in html
    assert "<strong>Standardize column names</strong> &mdash; defaults" in html


def test_tables_hide_index_and_have_scroll_container() -> None:
    df = pd.DataFrame({"value": [1, 2]})
    result = OperationResult(
        df=df,
        title="Table operation",
        tables=[pd.DataFrame({"label": ["a"], "count": [1]}, index=["hidden"])],
        figures=[],
        log=[],
        notes=[],
    )

    html = build_html_report([result], df, df, "Custom", ["summary_statistics"], {})

    assert "table-scroll" in html
    assert "<th>label</th>" in html
    assert "hidden" not in html


def test_user_text_is_escaped_in_tables_and_run_details() -> None:
    malicious = "<script>alert('x')</script>"
    df = pd.DataFrame({malicious: [malicious]})
    result = OperationResult(
        df=df,
        title=malicious,
        tables=[pd.DataFrame({malicious: [malicious]})],
        figures=[go.Figure(go.Bar(x=[malicious], y=[1], name=malicious))],
        log=[malicious],
        notes=[malicious],
    )

    html = build_html_report(
        [result],
        df,
        df,
        malicious,
        ["unknown"],
        {"unknown": {"value": malicious}},
    )

    assert "<script>alert('x')</script>" not in html
    assert "&lt;script&gt;" in html


def test_cleaned_csv_bytes_is_utf8_csv() -> None:
    df = pd.DataFrame({"name": ["café"], "value": [1]})

    assert cleaned_csv_bytes(df) == df.to_csv(index=False).encode("utf-8")
