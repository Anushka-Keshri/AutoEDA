"""Tests for display-only column selection mapping."""

import pandas as pd

from ui import resolve_analysis_columns


def test_selected_columns_resolve_without_standardization() -> None:
    df = pd.DataFrame({"Amount ($)": [1, 2], "Region": ["north", "south"]})

    selected = resolve_analysis_columns(df, ["Amount ($)"], standardize_names=False)

    assert selected == ["Amount ($)"]


def test_selected_columns_resolve_after_standardization() -> None:
    df = pd.DataFrame({"Amount ($)": [1, 2], "Region": ["north", "south"]})

    selected = resolve_analysis_columns(df, ["Amount ($)"], standardize_names=True)

    assert selected == ["amount"]
