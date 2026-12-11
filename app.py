"""Streamlit interface for the AutoEDA pipeline."""

from __future__ import annotations

from hashlib import sha256
from io import BytesIO
from typing import Any

import pandas as pd
import streamlit as st

from operations import (
    AUTO_PIPELINE,
    OPERATIONS,
    OperationResult,
    detect_column_type,
    load_csv,
)
from report import build_html_report, cleaned_csv_bytes
from runner import get_warnings, run_pipeline
from ui import (
    apply_styles,
    render_column_overview,
    render_empty_state,
    render_header,
    render_pipeline_chips,
    resolve_analysis_columns,
)


_RECOMMENDED_OPERATIONS = {
    "standardize_columns",
    "normalize_missing",
    "remove_duplicates",
    "handle_missing",
    "summary_statistics",
    "missing_report",
    "outlier_detection",
    "correlation",
}

_IMPUTATION_LABELS = {
    "median_and_mode": "Median for numbers, most frequent for text",
    "mean_and_mode": "Mean for numbers, most frequent for text",
    "drop_missing_rows": "Drop rows with missing values",
    "keep_missing": "Keep missing values",
}


@st.cache_data
def _load_uploaded_csv(contents: bytes) -> pd.DataFrame:
    """Cache CSV parsing by file contents."""
    return load_csv(BytesIO(contents))


def _render_tables(result: OperationResult) -> None:
    """Render bounded operation tables."""
    for table in result.tables:
        st.dataframe(
            table.head(20),
            hide_index=True,
            use_container_width=True,
        )


def _render_saved_report() -> None:
    """Render generated session state and downloads across Streamlit reruns."""
    results: list[OperationResult] | None = st.session_state.get("results")
    if results is None:
        return

    original_df: pd.DataFrame = st.session_state["original_df"]
    cleaned_df: pd.DataFrame = st.session_state["cleaned_df"]
    operation_keys: list[str] = st.session_state["operation_keys"]
    metric_columns = st.columns(4)
    before_rows, after_rows = len(original_df), len(cleaned_df)
    before_columns, after_columns = len(original_df.columns), len(cleaned_df.columns)
    before_missing = int(original_df.isna().to_numpy().sum())
    after_missing = int(cleaned_df.isna().to_numpy().sum())

    duplicates_removed = 0
    previous_df = original_df
    for key, result in zip(operation_keys, results):
        if key == "remove_duplicates":
            duplicates_removed = max(0, len(previous_df) - len(result.df))
            break
        previous_df = result.df

    metric_columns[0].metric(
        "Rows",
        after_rows,
    )
    metric_columns[0].caption(f"before: {before_rows}")
    metric_columns[1].metric(
        "Columns",
        after_columns,
    )
    metric_columns[1].caption(f"before: {before_columns}")
    metric_columns[2].metric(
        "Missing values",
        after_missing,
    )
    metric_columns[2].caption(f"before: {before_missing}")
    metric_columns[3].metric(
        "Duplicate rows removed",
        duplicates_removed,
    )

    csv_column, html_column = st.columns(2)
    csv_column.download_button(
        "Download cleaned CSV",
        data=st.session_state["cleaned_csv"],
        file_name="autoeda_cleaned.csv",
        mime="text/csv",
        key="download_cleaned_csv",
        use_container_width=True,
    )
    html_column.download_button(
        "Download HTML report",
        data=st.session_state["html_report"],
        file_name="autoeda_report.html",
        mime="text/html",
        key="download_html_report",
        use_container_width=True,
    )

    cleaning_tab, analysis_tab, skipped_tab = st.tabs(
        ["🧹 Cleaning", "📊 Analysis", "⏭️ Skipped"]
    )
    cleaning_results = []
    analysis_results = []
    skipped_results = []
    for key, result in zip(operation_keys, results):
        if any(note.startswith("Not applicable") for note in result.notes):
            skipped_results.append((key, result))
        elif OPERATIONS[key]["category"] == "cleaning":
            cleaning_results.append((key, result))
        else:
            analysis_results.append((key, result))

    with cleaning_tab:
        if cleaning_results:
            for key, result in cleaning_results:
                with st.expander(OPERATIONS[key]["label"], expanded=True):
                    for line in result.log:
                        st.write(line)
                    _render_tables(result)
                    for note in result.notes:
                        st.caption(note)
        else:
            st.caption("No cleaning operations produced results.")

    with analysis_tab:
        if analysis_results:
            for key, result in analysis_results:
                st.subheader(OPERATIONS[key]["label"])
                _render_tables(result)
                for figure in result.figures:
                    st.plotly_chart(figure, use_container_width=True)
                for line in result.log:
                    st.write(line)
                for note in result.notes:
                    st.caption(note)
        else:
            st.caption("No analysis operations produced results.")

    with skipped_tab:
        if skipped_results:
            for key, result in skipped_results:
                label = OPERATIONS[key]["label"]
                for note in result.notes:
                    if note.startswith("Not applicable"):
                        reason = note.removeprefix("Not applicable:").strip()
                        st.write(f"{label}: {reason}")
        else:
            st.caption("No operations were skipped.")


def _render_operation_options(container: Any, key: str) -> dict[str, object]:
    """Render the checked operation's controls and return its internal options."""
    if key == "strip_string_values":
        casing = container.selectbox(
            "String casing",
            options=["none", "lowercase"],
            format_func=lambda value: {
                "none": "Preserve casing",
                "lowercase": "Lowercase",
            }[value],
            key="option_string_casing",
        )
        return {"casing": casing}

    if key == "handle_missing":
        threshold = container.slider(
            "Drop columns at or above this missing percentage",
            min_value=0.0,
            max_value=100.0,
            value=50.0,
            step=1.0,
            key="option_missing_threshold",
        )
        strategy = container.selectbox(
            "Missing-value strategy",
            options=list(_IMPUTATION_LABELS),
            format_func=lambda value: _IMPUTATION_LABELS[value],
            key="option_imputation_strategy",
        )
        return {"drop_threshold": threshold, "strategy": strategy}

    if key == "outlier_detection":
        method = container.selectbox(
            "Outlier method",
            options=["IQR", "Z-score"],
            key="option_outlier_method",
        )
        previous_method = st.session_state.get("_outlier_threshold_method")
        if previous_method != method:
            st.session_state["option_outlier_threshold"] = (
                1.5 if method == "IQR" else 3.0
            )
            st.session_state["_outlier_threshold_method"] = method
        st.session_state.setdefault(
            "option_outlier_threshold",
            1.5 if method == "IQR" else 3.0,
        )
        threshold = container.number_input(
            "Outlier threshold",
            min_value=0.0,
            step=0.5,
            key="option_outlier_threshold",
        )
        return {"method": method, "threshold": threshold}

    if key == "correlation":
        method = container.selectbox(
            "Correlation method",
            options=["Pearson", "Spearman"],
            key="option_correlation_method",
        )
        return {"method": method}

    return {}


def _render_operation_group(
    container: Any,
    category: str,
) -> list[str]:
    """Render preset controls and checkboxes for one operation category."""
    operation_keys = [
        key for key in AUTO_PIPELINE
        if OPERATIONS[key]["category"] == category
    ]
    recommended_keys = _RECOMMENDED_OPERATIONS.intersection(operation_keys)
    buttons = container.columns([2.2, 1.8, 1.3], gap="small")

    buttons[0].button(
        "Recommended",
        key=f"{category}_recommended",
        use_container_width=True,
        on_click=_set_operation_selection,
        args=(operation_keys, recommended_keys),
    )
    buttons[1].button(
        "Select all",
        key=f"{category}_select_all",
        use_container_width=True,
        on_click=_set_operation_selection,
        args=(operation_keys, set(operation_keys)),
    )
    buttons[2].button(
        "Clear",
        key=f"{category}_clear",
        use_container_width=True,
        on_click=_set_operation_selection,
        args=(operation_keys, set()),
    )

    selected = []
    for key in operation_keys:
        definition = OPERATIONS[key]
        card = container.container(border=True)
        with card:
            st.markdown(
                '<span class="autoeda-operation-marker"></span>',
                unsafe_allow_html=True,
            )
            checked = st.checkbox(
                f"{'🧹' if category == 'cleaning' else '📊'} {definition['label']}",
                key=f"select_{key}",
                help=definition["description"],
            )
            st.caption(definition["description"])
            if checked:
                selected.append(key)
                operation_options = _render_operation_options(card, key)
                if operation_options:
                    st.session_state.setdefault("custom_operation_options", {})[
                        key
                    ] = operation_options
            else:
                st.session_state.setdefault("custom_operation_options", {}).pop(
                    key, None
                )
    return selected


def _set_operation_selection(
    operation_keys: list[str],
    selected_keys: set[str],
) -> None:
    """Apply a panel's preset selection before widgets are rendered."""
    for key in operation_keys:
        st.session_state[f"select_{key}"] = key in selected_keys


def _set_analysis_columns(columns: list[object]) -> None:
    """Set the analysis selector value from its adjacent convenience buttons."""
    st.session_state["analysis_columns"] = columns


def _render_column_selection(
    df: pd.DataFrame,
    standardize_names: bool,
) -> list[object]:
    """Select original column labels and resolve them to post-cleaning labels."""
    original_names = list(df.columns)
    numeric_columns = [
        column
        for column in original_names
        if detect_column_type(df, column) == "numeric"
    ]
    selector_key = "analysis_columns"
    if selector_key not in st.session_state:
        st.session_state[selector_key] = original_names
    previous_selection = st.session_state.get(selector_key, original_names)
    valid_selection = [
        column for column in previous_selection if column in original_names
    ]
    if valid_selection != previous_selection:
        st.session_state[selector_key] = valid_selection
    st.subheader("Columns for analysis")
    selected_original_names = st.multiselect(
        "Columns for analysis",
        options=original_names,
        format_func=str,
        key=selector_key,
        label_visibility="collapsed",
    )
    buttons = st.columns([1.6, 1.1, 5], gap="small")
    buttons[0].button(
        "Select all numeric",
        key="select_numeric_columns",
        use_container_width=True,
        on_click=_set_analysis_columns,
        args=(numeric_columns,),
    )
    buttons[1].button(
        "Select all",
        key="select_all_analysis_columns",
        use_container_width=True,
        on_click=_set_analysis_columns,
        args=(original_names,),
    )
    st.caption("Applies to analysis operations only. Cleaning always uses all columns.")
    return resolve_analysis_columns(df, selected_original_names, standardize_names)


def _run_with_status(
    df: pd.DataFrame,
    operation_keys: list[str],
    options: dict[str, Any],
) -> list[OperationResult]:
    """Run selected operations individually so the status reflects each completion."""
    results: list[OperationResult] = []
    current_df = df.copy(deep=True)
    with st.status("Preparing report...", expanded=True) as status:
        try:
            for key in operation_keys:
                label = OPERATIONS[key]["label"]
                status.update(label=f"Running {label}...")
                operation_results = run_pipeline(current_df, [key], options)
                if operation_results:
                    result = operation_results[0]
                    results.append(result)
                    current_df = result.df
                status.write(f"✓ {label}")
            status.update(label="Report generated", state="complete", expanded=False)
        except Exception:
            status.update(label="Report generation failed", state="error")
            raise
    return results


def main() -> None:
    st.set_page_config(page_title="AutoEDA", page_icon="📊", layout="wide")
    apply_styles()

    with st.sidebar:
        uploaded_file = st.file_uploader("Upload a CSV file", type=["csv"])
        mode = st.radio("Mode", ["Automatic", "Custom"])
        can_generate = mode != "Custom" or any(
            st.session_state.get(f"select_{key}", False)
            for key in AUTO_PIPELINE
        )
        generate_clicked = st.button(
            "Generate report",
            type="primary",
            use_container_width=True,
            disabled=not can_generate,
        )

    if uploaded_file is None:
        render_header("Upload")
        render_empty_state()
        return

    contents = uploaded_file.getvalue()
    upload_signature = sha256(contents).hexdigest()
    if st.session_state.get("upload_signature") != upload_signature:
        st.session_state["upload_signature"] = upload_signature
        st.session_state["data_preview_choice"] = "Raw"
        for key in (
            "results",
            "cleaned_df",
            "html_report",
            "cleaned_csv",
            "original_df",
            "operation_keys",
        ):
            st.session_state.pop(key, None)

    try:
        df = _load_uploaded_csv(contents)
    except ValueError as exc:
        if str(exc) == "The uploaded CSV is empty.":
            st.error("The uploaded CSV is empty.")
        else:
            raise
        return

    generated_for_current_file = (
        st.session_state.get("results") is not None
        and st.session_state.get("upload_signature") == upload_signature
    )
    render_header(
        "Explore"
        if generated_for_current_file
        else ("Generate" if generate_clicked else "Choose operations")
    )

    st.success(f"Uploaded: {uploaded_file.name}")

    cleaned_preview = st.session_state.get("cleaned_df")
    preview_options = ["Raw"] + (["Cleaned"] if cleaned_preview is not None else [])
    st.subheader("Data preview")
    preview_choice = st.radio(
        "Data preview",
        preview_options,
        horizontal=True,
        key="data_preview_choice",
        label_visibility="collapsed",
    )
    preview_df = cleaned_preview if preview_choice == "Cleaned" else df
    st.dataframe(preview_df.head(10), hide_index=True, use_container_width=True)
    st.subheader("Column overview")
    render_column_overview(preview_df)

    if df.empty:
        st.warning("The uploaded CSV has no data rows.")

    options: dict[str, Any] = {}
    if mode == "Automatic":
        operation_keys = list(AUTO_PIPELINE)
        options["columns"] = resolve_analysis_columns(
            df,
            list(df.columns),
            standardize_names=True,
        )
        st.subheader("Automatic pipeline")
        render_pipeline_chips()
    else:
        st.markdown("<div style='height: 1.1rem'></div>", unsafe_allow_html=True)
        st.subheader("Select operations")
        cleaning_column, analysis_column = st.columns(2)
        cleaning_count = sum(
            bool(st.session_state.get(f"select_{key}", False))
            for key in AUTO_PIPELINE
            if OPERATIONS[key]["category"] == "cleaning"
        )
        analysis_count = sum(
            bool(st.session_state.get(f"select_{key}", False))
            for key in AUTO_PIPELINE
            if OPERATIONS[key]["category"] == "analysis"
        )
        with cleaning_column:
            cleaning_panel = st.container(border=True)
            with cleaning_panel:
                st.markdown(
                    '<span class="autoeda-panel-marker autoeda-panel-cleaning"></span>',
                    unsafe_allow_html=True,
                )
                st.markdown(
                    f"#### 🧹 Cleaning · {cleaning_count} of "
                    f"{sum(OPERATIONS[key]['category'] == 'cleaning' for key in AUTO_PIPELINE)} selected"
                )
            cleaning_selected = _render_operation_group(
                cleaning_panel,
                "cleaning",
            )
        with analysis_column:
            analysis_panel = st.container(border=True)
            with analysis_panel:
                st.markdown(
                    '<span class="autoeda-panel-marker autoeda-panel-analysis"></span>',
                    unsafe_allow_html=True,
                )
                st.markdown(
                    f"#### 📊 Analysis · {analysis_count} of "
                    f"{sum(OPERATIONS[key]['category'] == 'analysis' for key in AUTO_PIPELINE)} selected"
                )
            analysis_selected = _render_operation_group(
                analysis_panel,
                "analysis",
            )

        operation_keys = [
            key for key in AUTO_PIPELINE
            if key in cleaning_selected or key in analysis_selected
        ]
        columns_are_standardized = "standardize_columns" in cleaning_selected
        options["columns"] = _render_column_selection(
            df,
            columns_are_standardized,
        )
        options.update(st.session_state.get("custom_operation_options", {}))

        for warning in get_warnings(operation_keys):
            st.warning(warning)
        if not operation_keys:
            st.info("Select at least one operation")

    if generate_clicked:
        results = _run_with_status(df, operation_keys, options)
        cleaned_df = results[-1].df if results else df.copy(deep=True)
        html_report = build_html_report(
            results,
            df,
            cleaned_df,
            mode,
            operation_keys,
            options,
        )
        st.session_state["results"] = results
        st.session_state["cleaned_df"] = cleaned_df
        st.session_state["html_report"] = html_report
        st.session_state["cleaned_csv"] = cleaned_csv_bytes(cleaned_df)
        st.session_state["original_df"] = df.copy(deep=True)
        st.session_state["operation_keys"] = operation_keys
        st.session_state["mode"] = mode
        st.toast("Report ready")

    _render_saved_report()


if __name__ == "__main__":
    main()
