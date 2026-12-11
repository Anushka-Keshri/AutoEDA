"""Pipeline orchestration for AutoEDA operations."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

import pandas as pd

from operations import AUTO_PIPELINE, OPERATIONS, OperationResult


_IMPUTATION_WARNING = (
    "Missing-value imputation is selected without fake-missing token normalization. "
    "Run Normalize fake missing values first for more accurate results."
)


def get_warnings(operation_keys: list[str]) -> list[str]:
    """Return prerequisite warnings for a proposed operation selection."""
    selected = set(operation_keys)
    if "handle_missing" in selected and "normalize_missing" not in selected:
        return [_IMPUTATION_WARNING]
    return []


def run_pipeline(
    df: pd.DataFrame,
    operation_keys: list[str],
    options: dict[str, Any],
) -> list[OperationResult]:
    """Run selected operations in canonical order without mutating the input."""
    unknown_keys = [key for key in operation_keys if key not in OPERATIONS]
    if unknown_keys:
        unknown_list = ", ".join(sorted(set(unknown_keys)))
        raise ValueError(f"Unknown operation key(s): {unknown_list}")
    if not operation_keys:
        return []

    selected = set(operation_keys)
    ordered_keys = [key for key in AUTO_PIPELINE if key in selected]
    current_df = df.copy(deep=True)
    results: list[OperationResult] = []

    selected_columns = options.get("columns")
    if not isinstance(selected_columns, list):
        selected_columns = list(current_df.columns)

    for key in ordered_keys:
        definition = OPERATIONS[key]
        category = definition["category"]
        operation_columns = (
            selected_columns if category == "analysis" else list(current_df.columns)
        )
        operation_options = options.get(key, definition.get("default_options", {}))
        if not isinstance(operation_options, dict):
            raise TypeError(f"Options for operation '{key}' must be a dictionary.")

        operation = definition["fn"]
        result = operation(current_df, operation_columns, deepcopy(operation_options))
        if not isinstance(result, OperationResult):
            raise TypeError(
                f"Operation '{key}' returned {type(result).__name__}; "
                "expected OperationResult."
            )
        current_df = result.df
        results.append(result)

    return results
