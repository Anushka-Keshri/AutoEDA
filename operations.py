"""Core models, helpers, and operation registry for AutoEDA."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy import stats

from charts import bar_chart, correlation_heatmap, histogram


@dataclass
class OperationResult:
    """Data and presentation output produced by one EDA operation."""

    df: pd.DataFrame
    title: str
    tables: list[pd.DataFrame]
    figures: list[go.Figure]
    log: list[str]
    notes: list[str]


OperationFunction = Callable[
    [pd.DataFrame, list[str], dict[str, object]],
    OperationResult,
]


def load_csv(file: Any) -> pd.DataFrame:
    """Load an uploaded CSV or raise a clear error for an empty CSV."""
    try:
        return pd.read_csv(file)
    except pd.errors.EmptyDataError as exc:
        raise ValueError("The uploaded CSV is empty.") from exc


def normalize_column_name(name: object) -> str:
    """Convert a column name to a consistent snake_case-style name."""
    text = str(name).strip().lower()
    if not text:
        return "unnamed"

    result = []
    for char in text:
        if char.isalnum():
            result.append(char)
        else:
            result.append("_")

    normalized = "".join(result).strip("_")
    while "__" in normalized:
        normalized = normalized.replace("__", "_")
    return normalized or "unnamed"


def is_id_like(
    df: pd.DataFrame,
    column: str,
    high_cardinality_ratio: float = 0.95,
    minimum_rows: int = 20,
) -> bool:
    """Return True when an integer column looks like an identifier."""
    if column not in df.columns or len(df) < minimum_rows:
        return False
    if not pd.api.types.is_integer_dtype(df[column].dtype):
        return False

    non_null_count = int(df[column].count())
    if non_null_count == 0:
        return False
    unique_ratio = float(df[column].nunique(dropna=True)) / non_null_count
    return unique_ratio >= high_cardinality_ratio


def detect_column_type(
    df: pd.DataFrame,
    column: str,
    date_parse_ratio: float = 0.80,
) -> str:
    """Classify a column as numeric, datetime, categorical, text, or ID-like."""
    if column not in df.columns:
        return "unknown"
    if is_id_like(df, column):
        return "id"

    series = df[column]
    if pd.api.types.is_bool_dtype(series.dtype):
        return "categorical"
    if pd.api.types.is_numeric_dtype(series.dtype):
        return "numeric"
    if pd.api.types.is_datetime64_any_dtype(series.dtype):
        return "datetime"

    if pd.api.types.is_object_dtype(series.dtype) or isinstance(
        series.dtype, pd.StringDtype
    ):
        non_null = series.dropna()
        if non_null.empty:
            return "categorical"

        parsed = pd.to_datetime(non_null, errors="coerce", format="mixed")
        parse_ratio = float(parsed.notna().mean())
        distinct_count = int(parsed.dropna().nunique())
        if parse_ratio >= date_parse_ratio and distinct_count >= 2:
            return "datetime"

        unique_ratio = float(series.nunique(dropna=True)) / float(len(non_null))
        if unique_ratio >= 0.50:
            return "text"
        return "categorical"

    return "categorical"


def get_valid_columns(
    df: pd.DataFrame,
    columns: list[str] | None,
) -> list[str]:
    """Return selected columns that still exist in the dataframe."""
    if columns is None:
        return []
    return [column for column in columns if column in df.columns]


def get_numeric_columns(
    df: pd.DataFrame,
    columns: list[str] | None = None,
    exclude_id: bool = True,
) -> list[str]:
    """Return numeric columns, excluding ID-like columns when requested."""
    candidates = get_valid_columns(df, columns) if columns is not None else list(df.columns)
    result = []
    for column in candidates:
        if exclude_id and is_id_like(df, column):
            continue
        if detect_column_type(df, column) == "numeric":
            result.append(column)
    return result


def get_categorical_columns(
    df: pd.DataFrame,
    columns: list[str] | None = None,
    exclude_id: bool = True,
) -> list[str]:
    """Return categorical columns, excluding text and ID-like columns."""
    candidates = get_valid_columns(df, columns) if columns is not None else list(df.columns)
    result = []
    for column in candidates:
        if exclude_id and is_id_like(df, column):
            continue
        if detect_column_type(df, column) == "categorical":
            result.append(column)
    return result


def unique_column_names(names: list[str]) -> list[str]:
    """Make normalized column names unique by adding numeric suffixes."""
    used: set[str] = set()
    result: list[str] = []
    for name in names:
        base = normalize_column_name(name)
        candidate = base
        suffix = 2
        while candidate in used:
            candidate = f"{base}_{suffix}"
            suffix += 1
        used.add(candidate)
        result.append(candidate)
    return result


def not_applicable_result(
    df: pd.DataFrame,
    title: str,
    reason: str,
) -> OperationResult:
    """Create a standard not-applicable operation result."""
    return OperationResult(
        df=df,
        title=title,
        tables=[],
        figures=[],
        log=[],
        notes=[f"Not applicable: {reason}"],
    )


def standardize_columns(
    df: pd.DataFrame,
    columns: list[str],
    options: dict[str, object],
) -> OperationResult:
    """Standardize every column name and log how many names changed."""
    del columns, options
    cleaned = df.copy(deep=True)

    if cleaned.columns.empty:
        return OperationResult(
            df=cleaned,
            title="Standardize column names",
            tables=[pd.DataFrame(columns=["original_name", "new_name"])],
            figures=[],
            log=["Renamed 0 column names"],
            notes=[],
        )

    original_names = [str(name) for name in cleaned.columns]
    new_names = unique_column_names(original_names)
    renamed_count = sum(
        1 for original, new in zip(original_names, new_names)
        if original != new
    )
    details = pd.DataFrame(
        [
            {"original_name": original, "new_name": new}
            for original, new in zip(original_names, new_names)
            if original != new
        ],
        columns=["original_name", "new_name"],
    )
    cleaned.columns = new_names

    return OperationResult(
        df=cleaned,
        title="Standardize column names",
        tables=[details],
        figures=[],
        log=[
            f"Renamed {renamed_count} "
            f"{'column name' if renamed_count == 1 else 'column names'}"
        ],
        notes=[],
    )


def normalize_missing(
    df: pd.DataFrame,
    columns: list[str],
    options: dict[str, object],
) -> OperationResult:
    """Normalize exact fake-missing tokens in every string column to NaN."""
    del columns, options
    cleaned = df.copy(deep=True)
    fake_missing = {"na", "?", "-", "null"}
    replaced_count = 0
    details = []

    for column in cleaned.columns:
        series = cleaned[column]
        if not (
            pd.api.types.is_object_dtype(series.dtype)
            or pd.api.types.is_string_dtype(series.dtype)
        ):
            continue

        string_values = series.map(
            lambda value: value.strip().lower()
            if isinstance(value, str)
            else None
        )
        mask = series.notna() & (
            string_values.isin(fake_missing)
            | (string_values == "")
        )
        column_replaced = int(mask.sum())
        replaced_count += column_replaced
        if column_replaced:
            details.append({"column": column, "replaced_count": column_replaced})
        cleaned.loc[mask, column] = np.nan

    return OperationResult(
        df=cleaned,
        title="Normalize fake missing values",
        tables=[
            pd.DataFrame(details, columns=["column", "replaced_count"])
        ],
        figures=[],
        log=[
            f"Replaced {replaced_count} "
            f"{'fake-missing value' if replaced_count == 1 else 'fake-missing values'}"
        ],
        notes=[],
    )


def strip_string_values(
    df: pd.DataFrame,
    columns: list[str],
    options: dict[str, object],
) -> OperationResult:
    """Trim string values and optionally lowercase them; casing defaults to none."""
    del columns
    cleaned = df.copy(deep=True)
    casing = str(options.get("casing", "none")).lower()
    if casing not in {"none", "lowercase"}:
        casing = "none"

    changed_count = 0
    column_changes = []
    for column in cleaned.columns:
        series = cleaned[column]
        if not (
            pd.api.types.is_object_dtype(series.dtype)
            or pd.api.types.is_string_dtype(series.dtype)
        ):
            continue

        cleaned_values = []
        column_changed = 0
        for value in series:
            if not isinstance(value, str):
                cleaned_values.append(value)
                continue

            trimmed = value.strip()
            converted = trimmed.lower() if casing == "lowercase" else trimmed
            cleaned_values.append(converted)
            if converted != value:
                changed_count += 1
                column_changed += 1

        cleaned[column] = pd.Series(cleaned_values, index=cleaned.index, dtype=series.dtype)
        column_changes.append({"column": column, "changed_cells": column_changed})

    return OperationResult(
        df=cleaned,
        title="Clean string values",
        tables=[
            pd.DataFrame(column_changes, columns=["column", "changed_cells"])
        ],
        figures=[],
        log=[
            f"Changed {changed_count} "
            f"{'string cell' if changed_count == 1 else 'string cells'}"
        ],
        notes=[],
    )


def fix_dtypes(
    df: pd.DataFrame,
    columns: list[str],
    options: dict[str, object],
) -> OperationResult:
    """Safely convert numeric or date-like columns when at least 80% of values parse."""
    del columns, options
    cleaned = df.copy(deep=True)
    numeric_count = 0
    datetime_count = 0
    unchanged_count = 0
    parse_threshold = 0.80
    details = []

    for column in cleaned.columns:
        series = cleaned[column]
        if pd.api.types.is_numeric_dtype(series.dtype):
            continue
        if pd.api.types.is_bool_dtype(series.dtype):
            continue
        if pd.api.types.is_datetime64_any_dtype(series.dtype):
            continue

        non_null = series.dropna()
        if non_null.empty:
            continue

        numeric = pd.to_numeric(non_null, errors="coerce")
        numeric_parse_ratio = float(numeric.notna().mean())
        if numeric_parse_ratio >= parse_threshold:
            converted = pd.to_numeric(cleaned[column], errors="coerce")
            cleaned[column] = converted
            numeric_count += 1
            details.append(
                {
                    "column": column,
                    "action": "converted to numeric",
                    "parse_rate": numeric_parse_ratio * 100.0,
                }
            )
            continue

        parsed_dates = pd.to_datetime(non_null, errors="coerce", format="mixed")
        date_parse_ratio = float(parsed_dates.notna().mean())
        distinct_dates = int(parsed_dates.dropna().nunique())
        if date_parse_ratio >= parse_threshold and distinct_dates >= 2:
            cleaned[column] = pd.to_datetime(cleaned[column], errors="coerce")
            datetime_count += 1
            details.append(
                {
                    "column": column,
                    "action": "converted to datetime",
                    "parse_rate": date_parse_ratio * 100.0,
                }
            )
            continue

        unchanged_count += 1
        details.append(
            {
                "column": column,
                "action": "left unchanged: mixed types",
                "parse_rate": max(numeric_parse_ratio, date_parse_ratio) * 100.0,
            }
        )

    return OperationResult(
        df=cleaned,
        title="Fix data types",
        tables=[
            pd.DataFrame(details, columns=["column", "action", "parse_rate"])
        ],
        figures=[],
        log=[
            f"Converted {numeric_count} "
            f"{'column' if numeric_count == 1 else 'columns'} to numeric",
            f"Converted {datetime_count} "
            f"{'column' if datetime_count == 1 else 'columns'} to datetime",
            f"Left {unchanged_count} "
            f"{'mixed-type column' if unchanged_count == 1 else 'mixed-type columns'} unchanged",
        ],
        notes=[],
    )


def drop_empty(
    df: pd.DataFrame,
    columns: list[str],
    options: dict[str, object],
) -> OperationResult:
    """Remove fully empty rows and columns after missing tokens are normalized."""
    del columns, options
    cleaned = df.copy(deep=True)

    empty_rows = int(cleaned.isna().all(axis=1).sum()) if len(cleaned.columns) else 0
    if empty_rows:
        cleaned = cleaned.loc[~cleaned.isna().all(axis=1)].copy()

    empty_columns = int(cleaned.isna().all(axis=0).sum()) if len(cleaned.columns) else 0
    dropped_column_names = [
        str(column)
        for column, is_empty in zip(cleaned.columns, cleaned.isna().all(axis=0))
        if is_empty
    ]
    if empty_columns:
        cleaned = cleaned.loc[:, ~cleaned.isna().all(axis=0)].copy()
    empty_details = pd.DataFrame(
        [
            {
                "dropped_column_names": column_name,
                "dropped_row_count": empty_rows if index == 0 else np.nan,
            }
            for index, column_name in enumerate(dropped_column_names or [""])
        ],
        columns=["dropped_column_names", "dropped_row_count"],
    )

    return OperationResult(
        df=cleaned,
        title="Drop empty rows and columns",
        tables=[empty_details],
        figures=[],
        log=[
            f"Removed {empty_rows} "
            f"{'fully empty row' if empty_rows == 1 else 'fully empty rows'}",
            f"Removed {empty_columns} "
            f"{'fully empty column' if empty_columns == 1 else 'fully empty columns'}",
        ],
        notes=[],
    )


def remove_duplicates(
    df: pd.DataFrame,
    columns: list[str],
    options: dict[str, object],
) -> OperationResult:
    """Remove exact duplicate rows while keeping the first occurrence."""
    del columns, options
    cleaned = df.copy(deep=True)
    duplicate_mask = cleaned.duplicated(keep="first")
    duplicate_positions = np.flatnonzero(duplicate_mask.to_numpy()) + 1
    duplicate_count = int(duplicate_mask.sum())
    cleaned = cleaned.drop_duplicates(keep="first").copy()
    duplicate_details = pd.DataFrame(
        {"original_row_position": duplicate_positions[:20]},
        columns=["original_row_position"],
    )
    notes = []
    if duplicate_count > 20:
        notes.append(f"Showing the first 20 of {duplicate_count} removed row positions.")

    return OperationResult(
        df=cleaned,
        title="Remove duplicate rows",
        tables=[duplicate_details],
        figures=[],
        log=[
            f"Removed {duplicate_count} "
            f"{'duplicate row' if duplicate_count == 1 else 'duplicate rows'}"
        ],
        notes=notes,
    )


def handle_missing(
    df: pd.DataFrame,
    columns: list[str],
    options: dict[str, object],
) -> OperationResult:
    """Drop sparse columns and impute valid fields without changing ID-like columns."""
    del columns
    cleaned = df.copy(deep=True)
    strategy = str(options.get("strategy", "median_and_mode")).lower()
    valid_strategies = {
        "median_and_mode",
        "mean_and_mode",
        "drop_missing_rows",
        "keep_missing",
    }
    if strategy not in valid_strategies:
        strategy = "median_and_mode"

    try:
        drop_threshold = float(options.get("drop_threshold", 50.0))
    except (TypeError, ValueError):
        drop_threshold = 50.0
    drop_threshold = min(100.0, max(0.0, drop_threshold))

    if cleaned.empty:
        return OperationResult(
            df=cleaned,
            title="Handle missing values",
            tables=[
                pd.DataFrame(
                    columns=[
                        "column",
                        "missing_percentage",
                        "action",
                        "fill_value",
                    ]
                )
            ],
            figures=[],
            log=[
                f"Dropped 0 columns with >={drop_threshold:.1f}% missing values",
                "Imputed 0 numeric columns using median",
                "Imputed 0 categorical/text columns using mode",
                "Skipped 0 ID-like columns",
            ],
            notes=[],
        )

    missing_percentage = cleaned.isna().mean(axis=0) * 100.0
    details_by_column = {
        column: {
            "column": column,
            "missing_percentage": float(missing_percentage[column]),
            "action": "left",
            "fill_value": np.nan,
        }
        for column in cleaned.columns
    }
    dropped_columns = [
        column
        for column in cleaned.columns
        if float(missing_percentage[column]) >= drop_threshold
    ]
    if dropped_columns:
        for column in dropped_columns:
            details_by_column[column]["action"] = "dropped"
        cleaned = cleaned.drop(columns=dropped_columns).copy()

    removed_rows = 0
    numeric_count = 0
    categorical_count = 0
    skipped_id_count = 0

    if strategy == "drop_missing_rows":
        removed_rows = int(cleaned.isna().any(axis=1).sum())
        if removed_rows:
            cleaned = cleaned.dropna(axis=0, how="any").copy()
    elif strategy != "keep_missing":
        for column in cleaned.columns:
            if not cleaned[column].isna().any():
                continue
            if is_id_like(cleaned, column):
                skipped_id_count += 1
                details_by_column[column]["action"] = "skipped ID-like"
                continue

            if pd.api.types.is_numeric_dtype(cleaned[column].dtype):
                if strategy == "mean_and_mode":
                    replacement = cleaned[column].mean()
                    numeric_method = "mean"
                else:
                    replacement = cleaned[column].median()
                    numeric_method = "median"
                if pd.notna(replacement):
                    cleaned[column] = cleaned[column].fillna(replacement)
                    numeric_count += 1
                    details_by_column[column]["action"] = "imputed"
                    details_by_column[column]["fill_value"] = replacement
            else:
                modes = cleaned[column].mode(dropna=True)
                if not modes.empty:
                    cleaned[column] = cleaned[column].fillna(modes.iloc[0])
                    categorical_count += 1
                    details_by_column[column]["action"] = "imputed"
                    details_by_column[column]["fill_value"] = modes.iloc[0]

    logs = [
        f"Dropped {len(dropped_columns)} "
        f"{'column' if len(dropped_columns) == 1 else 'columns'} "
        f"with >={drop_threshold:.1f}% missing values"
    ]
    if strategy == "drop_missing_rows":
        logs.append(
            f"Removed {removed_rows} "
            f"{'row' if removed_rows == 1 else 'rows'} containing missing values"
        )
    elif strategy == "keep_missing":
        logs.append("Kept missing values unchanged")
        logs.append("Skipped 0 ID-like columns")
    else:
        numeric_method = "median" if strategy == "median_and_mode" else "mean"
        logs.append(
            f"Imputed {numeric_count} "
            f"{'numeric column' if numeric_count == 1 else 'numeric columns'} "
            f"using {numeric_method}"
        )
        logs.append(
            f"Imputed {categorical_count} "
            f"{'categorical/text column' if categorical_count == 1 else 'categorical/text columns'} "
            "using mode"
        )
        logs.append(
            f"Skipped {skipped_id_count} "
            f"{'ID-like column' if skipped_id_count == 1 else 'ID-like columns'}"
        )

    return OperationResult(
        df=cleaned,
        title="Handle missing values",
        tables=[
            pd.DataFrame(
                list(details_by_column.values()),
                columns=[
                    "column",
                    "missing_percentage",
                    "action",
                    "fill_value",
                ],
            )
        ],
        figures=[],
        log=logs,
        notes=[],
    )


# Summary tables use pandas aggregations so analysis remains fast and unchanged.
def summary_statistics(
    df: pd.DataFrame,
    columns: list[str],
    options: dict[str, object],
) -> OperationResult:
    """Summarize numeric and categorical columns without modifying df."""
    del options
    candidates = get_valid_columns(df, columns) if columns is not None else list(df.columns)
    if not candidates:
        return not_applicable_result(df, "Summary statistics", "no columns are available")

    numeric_names = get_numeric_columns(df, candidates)
    categorical_names = get_categorical_columns(df, candidates)
    tables: list[pd.DataFrame] = []

    if numeric_names:
        numeric_rows = []
        for column in numeric_names:
            series = pd.to_numeric(df[column], errors="coerce")
            numeric_rows.append(
                {
                    "column": column,
                    "count": int(series.count()),
                    "mean": float(series.mean()) if series.notna().any() else np.nan,
                    "median": float(series.median()) if series.notna().any() else np.nan,
                    "min": float(series.min()) if series.notna().any() else np.nan,
                    "max": float(series.max()) if series.notna().any() else np.nan,
                    "std": float(series.std()) if series.count() > 1 else np.nan,
                }
            )
        tables.append(pd.DataFrame(numeric_rows).set_index("column"))

    if categorical_names:
        categorical_rows = []
        for column in categorical_names:
            series = df[column].dropna()
            if series.empty:
                most_frequent = np.nan
                frequency = 0
            else:
                counts = series.astype(str).value_counts()
                most_frequent = counts.index[0]
                frequency = int(counts.iloc[0])
            categorical_rows.append(
                {
                    "column": column,
                    "count": int(df[column].count()),
                    "unique": int(df[column].nunique(dropna=True)),
                    "most_frequent": most_frequent,
                    "frequency": frequency,
                }
            )
        tables.append(pd.DataFrame(categorical_rows).set_index("column"))

    if not tables:
        return not_applicable_result(
            df,
            "Summary statistics",
            "no numeric or categorical columns are available",
        )

    return OperationResult(
        df=df,
        title="Summary statistics",
        tables=tables,
        figures=[],
        log=[],
        notes=[],
    )


# Missing values are reported before imputation, preserving the pre-cleaning evidence.
def missing_report(
    df: pd.DataFrame,
    columns: list[str],
    options: dict[str, object],
) -> OperationResult:
    """Count missing values and percentages for each available column."""
    del options
    candidates = get_valid_columns(df, columns) if columns is not None else list(df.columns)
    if not candidates:
        return not_applicable_result(df, "Missing-value report", "no columns are available")

    row_count = len(df)
    rows = []
    for column in candidates:
        missing_count = int(df[column].isna().sum())
        missing_percentage = (
            float(missing_count / row_count * 100.0) if row_count else 0.0
        )
        rows.append(
            {
                "column": column,
                "missing_count": missing_count,
                "missing_percentage": missing_percentage,
                "dtype": str(df[column].dtype),
            }
        )

    table = pd.DataFrame(rows).set_index("column")
    total_missing = int(df[candidates].isna().sum().sum())
    notes = [] if total_missing else ["No missing values found"]
    return OperationResult(
        df=df,
        title="Missing-value report",
        tables=[table],
        figures=[],
        log=[],
        notes=notes,
    )


# Exact duplicate counting uses pandas' keep-first rule without removing any data.
def duplicate_report(
    df: pd.DataFrame,
    columns: list[str],
    options: dict[str, object],
) -> OperationResult:
    """Report exact duplicate rows without modifying df."""
    del columns, options
    if df.empty:
        return not_applicable_result(df, "Duplicate report", "no usable rows are available")

    duplicate_count = int(df.duplicated(keep="first").sum())
    percentage = float(duplicate_count / len(df) * 100.0)
    table = pd.DataFrame(
        [
            {
                "full_row_count": len(df),
                "duplicate_row_count": duplicate_count,
                "duplicate_percentage": percentage,
            }
        ]
    )
    notes = ["No duplicate rows found"] if duplicate_count == 0 else []
    return OperationResult(
        df=df,
        title="Duplicate report",
        tables=[table],
        figures=[],
        log=[],
        notes=notes,
    )


# Histograms sample only rendering data; the dataframe and all operation outputs stay intact.
def distributions(
    df: pd.DataFrame,
    columns: list[str],
    options: dict[str, object],
) -> OperationResult:
    """Create histograms for numeric columns and top-20 bar charts for categories."""
    del options
    candidates = get_valid_columns(df, columns) if columns is not None else list(df.columns)
    if not candidates:
        return not_applicable_result(
            df,
            "Distributions",
            "no numeric or categorical columns are available",
        )

    figures: list[go.Figure] = []
    for column in candidates:
        if is_id_like(df, column):
            continue
        column_type = detect_column_type(df, column)
        if column_type == "numeric":
            figures.append(histogram(df[column], f"Distribution of {column}"))
        elif column_type == "categorical":
            figures.append(bar_chart(df[column], f"Distribution of {column}", 20))

    if not figures:
        return not_applicable_result(
            df,
            "Distributions",
            "no numeric or categorical columns are available",
        )
    return OperationResult(
        df=df,
        title="Distributions",
        tables=[],
        figures=figures,
        log=[],
        notes=[],
    )


# IQR 1.5 is a robust conventional rule; Z-score 3.0 flags values beyond three standard deviations.
def outlier_detection(
    df: pd.DataFrame,
    columns: list[str],
    options: dict[str, object],
) -> OperationResult:
    """Flag numeric outliers using IQR or Z-score; never remove rows."""
    candidates = get_valid_columns(df, columns) if columns is not None else list(df.columns)
    numeric_names = get_numeric_columns(df, candidates)
    if not numeric_names:
        return not_applicable_result(
            df,
            "Outlier detection",
            "no numeric columns are available",
        )

    method = str(options.get("method", "IQR")).upper()
    if method not in {"IQR", "Z-SCORE", "ZSCORE"}:
        method = "IQR"
    default_threshold = 1.5 if method == "IQR" else 3.0
    try:
        threshold = float(options.get("threshold", default_threshold))
    except (TypeError, ValueError):
        threshold = default_threshold

    rows = []
    for column in numeric_names:
        values = pd.to_numeric(df[column], errors="coerce").dropna()
        if values.empty:
            continue
        if method == "IQR":
            q1 = float(values.quantile(0.25))
            q3 = float(values.quantile(0.75))
            iqr = q3 - q1
            lower = q1 - threshold * iqr
            upper = q3 + threshold * iqr
            outlier_mask = (values < lower) | (values > upper)
        else:
            z_scores = stats.zscore(values.to_numpy(dtype=float), ddof=0)
            std = float(values.std(ddof=0))
            mean = float(values.mean())
            if std == 0 or len(values) < 2 or not np.isfinite(z_scores).all():
                lower = np.nan
                upper = np.nan
                outlier_mask = pd.Series(False, index=values.index)
            else:
                lower = mean - threshold * std
                upper = mean + threshold * std
                outlier_mask = pd.Series(
                    np.abs(z_scores) > threshold,
                    index=values.index,
                )

        outlier_count = int(outlier_mask.sum())
        outlier_percentage = float(outlier_count / len(values) * 100.0)
        rows.append(
            {
                "column": column,
                "method": "IQR" if method == "IQR" else "Z-score",
                "threshold": threshold,
                "lower_bound": lower,
                "upper_bound": upper,
                "outlier_count": outlier_count,
                "outlier_percentage": outlier_percentage,
            }
        )

    if not rows:
        return not_applicable_result(
            df,
            "Outlier detection",
            "no numeric values are available",
        )
    return OperationResult(
        df=df,
        title="Outlier detection",
        tables=[pd.DataFrame(rows).set_index("column")],
        figures=[],
        log=[],
        notes=["Outliers are flagged only; no rows were removed."],
    )


# Pearson is linear; Spearman is rank-based and is more robust to monotonic non-linear patterns.
def correlation(
    df: pd.DataFrame,
    columns: list[str],
    options: dict[str, object],
) -> OperationResult:
    """Create a Pearson or Spearman correlation heatmap for numeric columns."""
    candidates = get_valid_columns(df, columns) if columns is not None else list(df.columns)
    numeric_names = get_numeric_columns(df, candidates)
    if len(numeric_names) < 2:
        return not_applicable_result(
            df,
            "Correlation heatmap",
            "at least two numeric columns are required",
        )

    method = str(options.get("method", "Pearson")).lower()
    if method not in {"pearson", "spearman"}:
        method = "pearson"
    matrix = df[numeric_names].corr(method=method)
    return OperationResult(
        df=df,
        title="Correlation heatmap",
        tables=[matrix],
        figures=[correlation_heatmap(matrix, f"{method.title()} correlation heatmap")],
        log=[],
        notes=[],
    )


# Skewness uses |value| < 0.5 symmetric, 0.5-1.0 moderate, and >=1.0 highly skewed.
def skewness(
    df: pd.DataFrame,
    columns: list[str],
    options: dict[str, object],
) -> OperationResult:
    """Calculate skewness for non-ID numeric columns."""
    del options
    candidates = get_valid_columns(df, columns) if columns is not None else list(df.columns)
    numeric_names = get_numeric_columns(df, candidates)
    if not numeric_names:
        return not_applicable_result(
            df,
            "Skewness report",
            "no numeric columns are available",
        )

    rows = []
    for column in numeric_names:
        values = pd.to_numeric(df[column], errors="coerce").dropna()
        if len(values) < 3 or float(values.nunique()) < 2:
            interpretation = "not applicable"
            score = np.nan
        else:
            score = float(values.skew())
            magnitude = abs(score)
            if magnitude < 0.5:
                interpretation = "approximately symmetric"
            elif magnitude < 1.0:
                interpretation = "moderately skewed"
            else:
                interpretation = "highly skewed"
        rows.append(
            {
                "column": column,
                "skewness": score,
                "interpretation": interpretation,
            }
        )

    if not rows:
        return not_applicable_result(
            df,
            "Skewness report",
            "no valid numeric values are available",
        )
    return OperationResult(
        df=df,
        title="Skewness report",
        tables=[pd.DataFrame(rows).set_index("column")],
        figures=[],
        log=[],
        notes=[],
    )


def _operation_not_implemented(
    df: pd.DataFrame,
    columns: list[str],
    options: dict[str, object],
) -> OperationResult:
    """Temporary Phase 1 placeholder for an operation not yet implemented."""
    del columns, options
    return not_applicable_result(df, "Operation pending", "implementation not added")


AUTO_PIPELINE = [
    "standardize_columns",
    "normalize_missing",
    "strip_string_values",
    "fix_dtypes",
    "drop_empty",
    "duplicate_report",
    "remove_duplicates",
    "missing_report",
    "handle_missing",
    "summary_statistics",
    "distributions",
    "outlier_detection",
    "correlation",
    "skewness",
]


OPERATIONS: dict[str, dict[str, Any]] = {
    "standardize_columns": {
        "label": "Standardize column names",
        "category": "cleaning",
        "description": "Convert column names to consistent snake_case names.",
        "fn": standardize_columns,
        "default_options": {},
    },
    "normalize_missing": {
        "label": "Normalize fake missing values",
        "category": "cleaning",
        "description": "Convert common fake-missing tokens to NaN.",
        "fn": normalize_missing,
        "default_options": {},
    },
    "strip_string_values": {
        "label": "Clean string values",
        "category": "cleaning",
        "description": "Trim string whitespace and optionally normalize casing.",
        "fn": strip_string_values,
        "default_options": {"casing": "none"},
    },
    "fix_dtypes": {
        "label": "Fix data types",
        "category": "cleaning",
        "description": "Convert numeric strings and date-like columns.",
        "fn": fix_dtypes,
        "default_options": {},
    },
    "drop_empty": {
        "label": "Drop empty rows and columns",
        "category": "cleaning",
        "description": "Remove fully empty rows and fully empty columns.",
        "fn": drop_empty,
        "default_options": {},
    },
    "duplicate_report": {
        "label": "Duplicate report",
        "category": "analysis",
        "description": "Report exact duplicate rows.",
        "fn": duplicate_report,
        "default_options": {},
    },
    "remove_duplicates": {
        "label": "Remove duplicate rows",
        "category": "cleaning",
        "description": "Remove exact duplicate rows.",
        "fn": remove_duplicates,
        "default_options": {},
    },
    "missing_report": {
        "label": "Missing-value report",
        "category": "analysis",
        "description": "Report missing values before imputation.",
        "fn": missing_report,
        "default_options": {},
    },
    "handle_missing": {
        "label": "Handle missing values",
        "category": "cleaning",
        "description": "Drop high-missing columns and impute remaining values.",
        "fn": handle_missing,
        "default_options": {
            "drop_threshold": 50.0,
            "strategy": "median_and_mode",
        },
    },
    "summary_statistics": {
        "label": "Summary statistics",
        "category": "analysis",
        "description": "Summarize numeric and categorical columns.",
        "fn": summary_statistics,
        "default_options": {},
    },
    "distributions": {
        "label": "Distributions",
        "category": "analysis",
        "description": "Create numeric histograms and categorical bar charts.",
        "fn": distributions,
        "default_options": {},
    },
    "outlier_detection": {
        "label": "Outlier detection",
        "category": "analysis",
        "description": "Flag IQR or Z-score outliers without removing rows.",
        "fn": outlier_detection,
        "default_options": {"method": "IQR", "threshold": 1.5},
    },
    "correlation": {
        "label": "Correlation heatmap",
        "category": "analysis",
        "description": "Create Pearson or Spearman correlations.",
        "fn": correlation,
        "default_options": {"method": "Pearson"},
    },
    "skewness": {
        "label": "Skewness report",
        "category": "analysis",
        "description": "Calculate skewness for valid numeric columns.",
        "fn": skewness,
        "default_options": {},
    },
}
