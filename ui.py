"""Small presentation helpers and styles for the AutoEDA Streamlit app."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from operations import (
    AUTO_PIPELINE,
    OPERATIONS,
    detect_column_type,
    unique_column_names,
)


_STYLES = """
<style>
  :root {
    --autoeda-accent: #2864a5;
    --autoeda-border: #dce3eb;
    --autoeda-surface: #ffffff;
    --autoeda-muted: #637083;
  }
  .block-container { padding-top: 1.4rem; max-width: 1200px; }
  .autoeda-banner {
    border: 1px solid var(--autoeda-border);
    border-left: 5px solid var(--autoeda-accent);
    border-radius: 12px;
    padding: 1.05rem 1.35rem;
    margin-bottom: 1rem;
    background: linear-gradient(110deg, #f7faff, #ffffff);
  }
  .autoeda-title { font-size: 2rem; font-weight: 750; margin: 0; color: #17283c; }
  .autoeda-tagline { color: var(--autoeda-muted); margin: .2rem 0 .85rem; }
  .autoeda-steps { display: flex; flex-wrap: wrap; align-items: center; gap: .45rem; }
  .autoeda-step {
    border: 1px solid var(--autoeda-border);
    border-radius: 999px;
    padding: .25rem .7rem;
    color: var(--autoeda-muted);
    font-size: .86rem;
    background: #fff;
  }
  .autoeda-step.active {
    border-color: var(--autoeda-accent);
    color: var(--autoeda-accent);
    font-weight: 700;
    background: #edf5ff;
  }
  .autoeda-arrow { color: #91a0b0; }
  .autoeda-empty {
    border: 1px solid var(--autoeda-border);
    border-radius: 12px;
    padding: 1.1rem 1.3rem;
    background: #fbfcfe;
  }
  .autoeda-empty h3 { margin: 0 0 .8rem; }
  .autoeda-empty-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: .8rem; }
  .autoeda-empty-step {
    border: 1px solid var(--autoeda-border);
    border-radius: 9px;
    padding: .8rem;
    background: white;
  }
  .autoeda-chip-row { display: flex; flex-wrap: wrap; gap: .45rem; }
  .autoeda-chip {
    border: 1px solid var(--autoeda-border);
    border-radius: 999px;
    padding: .32rem .65rem;
    background: white;
    font-size: .85rem;
  }
  .autoeda-chip-number { color: var(--autoeda-accent); font-weight: 750; margin-right: .25rem; }
  div[data-testid="stVerticalBlockBorderWrapper"] {
    border-color: var(--autoeda-border);
    border-radius: 11px;
  }
  div[data-testid="stVerticalBlockBorderWrapper"]:has(.autoeda-panel-cleaning) {
    background: #f7fbff;
    border-top: 4px solid #2864a5;
    border-radius: 10px;
  }
  div[data-testid="stVerticalBlockBorderWrapper"]:has(.autoeda-panel-analysis) {
    background: #f6fbf8;
    border-top: 4px solid #27845b;
    border-radius: 10px;
  }
  div[data-testid="stVerticalBlockBorderWrapper"]:has(.autoeda-operation-marker) {
    background: rgba(255,255,255,.82);
    border-radius: 9px;
    margin: .35rem 0;
  }
  div[data-testid="stVerticalBlockBorderWrapper"]:has(.autoeda-operation-marker) > div {
    padding: .5rem .75rem;
  }
  .autoeda-operation-card div[data-testid="stMarkdownContainer"] p {
    margin-bottom: .15rem;
  }
  div[data-testid="stButton"] > button {
    white-space: nowrap;
    word-break: keep-all;
    max-width: 100%;
    font-size: .9rem;
    padding-left: .35rem;
    padding-right: .35rem;
  }
  @media (max-width: 900px) {
    div[data-testid="stButton"] > button {
      font-size: .78rem;
    }
  }
</style>
"""


def apply_styles() -> None:
    """Inject shared page styling."""
    st.markdown(_STYLES, unsafe_allow_html=True)


def render_header(current_step: str) -> None:
    """Render the app banner and highlighted workflow step."""
    steps = ["Upload", "Choose operations", "Generate", "Explore"]
    step_markup = []
    for index, step in enumerate(steps):
        state = "active" if step == current_step else ""
        step_markup.append(
            f'<span class="autoeda-step {state}">{index + 1}. {step}</span>'
        )
    markup = '<span class="autoeda-arrow">→</span>'.join(step_markup)
    st.markdown(
        '<div class="autoeda-banner">'
        '<div class="autoeda-title">AutoEDA</div>'
        '<div class="autoeda-tagline">Explore, clean, and understand your CSV data.</div>'
        f'<div class="autoeda-steps">{markup}</div>'
        "</div>",
        unsafe_allow_html=True,
    )


def render_empty_state() -> None:
    """Explain the workflow and modes before a file is uploaded."""
    st.markdown(
        """
        <div class="autoeda-empty">
          <h3>How it works</h3>
          <div class="autoeda-empty-grid">
            <div class="autoeda-empty-step"><strong>1. Upload</strong><br>Choose a CSV file from the sidebar.</div>
            <div class="autoeda-empty-step"><strong>2. Choose operations</strong><br>Use Automatic mode for the full pipeline or Custom mode to choose cleaning and analysis steps.</div>
            <div class="autoeda-empty-step"><strong>3. Generate and explore</strong><br>Generate the report, inspect results, and download the cleaned CSV or HTML report.</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_column_overview(df: pd.DataFrame) -> None:
    """Display column type, missing percentage, and distinct-value count."""
    rows = []
    row_count = len(df)
    for column in df.columns:
        missing_count = int(df[column].isna().sum())
        missing_percentage = (
            100.0 * missing_count / row_count if row_count else 0.0
        )
        rows.append(
            {
                "Column": str(column),
                "Detected type": detect_column_type(df, column),
                "Missing %": f"{missing_percentage:.0f}%",
                "Unique values": int(df[column].nunique(dropna=True)),
            }
        )
    st.dataframe(
        pd.DataFrame(rows),
        hide_index=True,
        use_container_width=True,
    )
    st.caption(
        "Types and missing % are detected on the raw file. Fake-missing tokens "
        "such as ? and - are not counted until cleaned."
    )


def render_pipeline_chips() -> None:
    """Show Automatic mode's operation order as labeled chips."""
    chips = "".join(
        f'<span class="autoeda-chip"><span class="autoeda-chip-number">{index}.</span>'
        f'{OPERATIONS[key]["label"]}</span>'
        for index, key in enumerate(AUTO_PIPELINE, start=1)
    )
    st.markdown(
        f'<div class="autoeda-chip-row">{chips}</div>',
        unsafe_allow_html=True,
    )


def resolve_analysis_columns(
    df: pd.DataFrame,
    selected_columns: list[object],
    standardize_names: bool,
) -> list[object]:
    """Resolve selected raw labels to the names present during analysis."""
    if not standardize_names:
        return selected_columns
    standardized_names = unique_column_names([str(column) for column in df.columns])
    mapping = dict(zip(df.columns, standardized_names))
    return [mapping[column] for column in selected_columns]
