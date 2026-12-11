"""Standalone HTML report generation for AutoEDA."""

from __future__ import annotations

import re
from typing import Any

import pandas as pd
import plotly.graph_objects as go
from jinja2 import Environment, select_autoescape
from markupsafe import Markup

from operations import OPERATIONS, OperationResult


_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>AutoEDA Report</title>
  <style>
    :root { --accent: #2864a5; --border: #d7dee8; --surface: #fff; --stripe: #f4f7fb; }
    * { box-sizing: border-box; }
    body {
      font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      margin: 2rem auto; max-width: 1000px; padding: 0 1.25rem; color: #202b38;
      line-height: 1.55; background: #fff;
    }
    h1, h2, h3 { line-height: 1.25; }
    h1 { margin-bottom: 1rem; }
    h2 { color: var(--accent); margin-top: 0; }
    h3 { margin: 1.25rem 0 0.6rem; }
    section { margin: 1.75rem 0; scroll-margin-top: 5rem; }
    .toc {
      position: sticky; top: 0; z-index: 5; display: flex; flex-wrap: wrap; gap: 1rem;
      padding: 0.75rem 1rem; background: rgba(255,255,255,.96);
      border: 1px solid var(--border); border-radius: 0.55rem;
    }
    .toc a { color: var(--accent); text-decoration: none; font-weight: 600; }
    .overview { display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 0.8rem; }
    .card, .operation-card {
      border: 1px solid var(--border); border-radius: 0.6rem; padding: 1rem;
      background: var(--surface);
    }
    .card-label { color: #526170; font-size: 0.9rem; }
    .card-value { margin-top: 0.35rem; font-size: 1.1rem; font-weight: 650; }
    .card-value span { color: #647384; font-weight: 400; }
    .operation-card { margin: 0.9rem 0; }
    .operation-card h3 { margin-top: 0; }
    .table-scroll { overflow-x: auto; margin: 0.8rem 0 1rem; }
    table { border-collapse: collapse; min-width: 100%; font-size: 0.92rem; }
    th, td { border: 1px solid var(--border); padding: 0.5rem 0.65rem; text-align: left; }
    th { background: #eaf0f7; }
    tbody tr:nth-child(even) { background: var(--stripe); }
    pre { background: var(--stripe); padding: 0.7rem; overflow-x: auto; white-space: pre-wrap; }
    .note, .muted { color: #596777; }
    .figure { margin: 1rem 0; overflow-x: auto; }
    ul, ol { padding-left: 1.4rem; }
    @media (max-width: 560px) {
      body { padding: 0 0.8rem; margin-top: 1rem; }
      .toc { gap: 0.6rem 1rem; }
    }
  </style>
</head>
<body>
  <h1>AutoEDA Report</h1>

  <section id="overview">
    <h2>Overview</h2>
    <div class="overview">
      <div class="card"><div class="card-label">Rows</div><div class="card-value">{{ before_rows }} <span>before</span> &rarr; {{ after_rows }} <span>after</span></div></div>
      <div class="card"><div class="card-label">Columns</div><div class="card-value">{{ before_columns }} <span>before</span> &rarr; {{ after_columns }} <span>after</span></div></div>
      <div class="card"><div class="card-label">Missing values</div><div class="card-value">{{ before_missing }} <span>before</span> &rarr; {{ after_missing }} <span>after</span></div></div>
      <div class="card"><div class="card-label">Duplicate rows removed</div><div class="card-value">{{ duplicates_removed_label }}</div></div>
    </div>
  </section>

  <nav class="toc" aria-label="Report contents">
    <a href="#overview">Overview</a>
    <a href="#run-details">Run details</a>
    <a href="#cleaning">Cleaning</a>
    <a href="#analysis">Analysis</a>
    <a href="#skipped">Skipped operations</a>
  </nav>

  <section id="run-details">
    <h2>Run details</h2>
    <p><strong>Mode:</strong> {{ mode }}</p>
    <h3>Operations executed in order</h3>
    {% if run_operations %}
      <ol>
      {% for operation in run_operations %}
        <li><strong>{{ operation.label }}</strong> &mdash; {{ operation.options }}</li>
      {% endfor %}
      </ol>
    {% else %}
      <p class="muted">No operations were selected.</p>
    {% endif %}
  </section>

  <section id="cleaning">
    <h2>Cleaning</h2>
    {% if cleaning_logs %}
      {% if cleaning_logs|length == 1 %}
        <p>{{ cleaning_logs[0] }}</p>
      {% else %}
        <ul>{% for line in cleaning_logs %}<li>{{ line }}</li>{% endfor %}</ul>
      {% endif %}
    {% else %}
      <p class="muted">No cleaning logs.</p>
    {% endif %}
    {% for operation in cleaning_operations %}
      <article class="operation-card">
        <h3>{{ operation.title }}</h3>
        {% for table in operation.tables %}<div class="table-scroll">{{ table }}</div>{% endfor %}
        {% for figure in operation.figures %}<div class="figure">{{ figure }}</div>{% endfor %}
        {% if operation.notes %}
          {% if operation.notes|length == 1 %}
            <p class="note">{{ operation.notes[0] }}</p>
          {% else %}
            <h4>Notes</h4><ul>{% for note in operation.notes %}<li>{{ note }}</li>{% endfor %}</ul>
          {% endif %}
        {% endif %}
      </article>
    {% endfor %}
  </section>

  <section id="analysis">
    <h2>Analysis</h2>
    {% if analysis_operations %}
      {% for operation in analysis_operations %}
        <article class="operation-card">
          <h3>{{ operation.title }}</h3>
          {% for table in operation.tables %}<div class="table-scroll">{{ table }}</div>{% endfor %}
          {% for figure in operation.figures %}<div class="figure">{{ figure }}</div>{% endfor %}
          {% if operation.notes %}
            {% if operation.notes|length == 1 %}
              <p class="note">{{ operation.notes[0] }}</p>
            {% else %}
              <h4>Notes</h4><ul>{% for note in operation.notes %}<li>{{ note }}</li>{% endfor %}</ul>
            {% endif %}
          {% endif %}
        </article>
      {% endfor %}
    {% else %}
      <p class="muted">No analysis operations produced results.</p>
    {% endif %}
  </section>

  <section id="skipped">
    <h2>Skipped operations</h2>
    {% if skipped_operations %}
      <ul>{% for operation in skipped_operations %}
        <li><strong>{{ operation.label }}:</strong> {{ operation.reason }}</li>
      {% endfor %}</ul>
    {% else %}
      <p class="muted">No operations were skipped.</p>
    {% endif %}
  </section>
</body>
</html>
"""

_ENVIRONMENT = Environment(
    autoescape=select_autoescape(default=True),
    trim_blocks=True,
    lstrip_blocks=True,
)


def _missing_total(df: pd.DataFrame) -> int:
    """Count missing cells, including dataframes with no columns."""
    return int(df.isna().to_numpy().sum())


def _table_preview(table: pd.DataFrame) -> Markup:
    """Render an escaped, index-free table containing at most 20 data rows."""
    preview = table.head(20)
    if preview.index.name is not None:
        preview = preview.reset_index()
    html = preview.to_html(
        index=False,
        escape=True,
        border=0,
        na_rep="",
    )
    return Markup(html)


def _figure_html(figure: go.Figure, include_plotlyjs: bool) -> Markup:
    """Render a Plotly figure with its JavaScript included only when requested."""
    html = figure.to_html(
        full_html=False,
        include_plotlyjs=True if include_plotlyjs else False,
    )
    return Markup(html)


def _format_option_value(value: Any) -> str:
    """Convert an option value to a compact, readable single-line value."""
    if isinstance(value, (list, tuple, set)):
        return "[" + ", ".join(str(item) for item in value) + "]"
    if isinstance(value, dict):
        return ", ".join(f"{key}: {item}" for key, item in value.items())
    return str(value)


def _operation_options(
    operation_key: str,
    options: dict[str, Any],
) -> dict[str, Any]:
    """Combine registry defaults with explicit per-operation options."""
    definition = OPERATIONS.get(operation_key, {})
    defaults = definition.get("default_options", {})
    resolved = dict(defaults) if isinstance(defaults, dict) else {}
    supplied = options.get(operation_key, {})
    if isinstance(supplied, dict):
        resolved.update(supplied)

    selected_columns = options.get("columns")
    if selected_columns is not None and definition.get("category") == "analysis":
        resolved["columns"] = selected_columns
    return resolved


def _format_operation_options(operation_key: str, options: dict[str, Any]) -> str:
    resolved = _operation_options(operation_key, options)
    if not resolved:
        return "defaults"
    return ", ".join(
        f"{key}: {_format_option_value(value)}"
        for key, value in resolved.items()
    )


def _pluralize_log(line: str) -> str:
    """Use singular nouns in operation logs when their count is exactly one."""
    singular_forms = {
        "duplicate rows": "duplicate row",
        "column names": "column name",
        "fully empty rows": "fully empty row",
        "fully empty columns": "fully empty column",
        "numeric columns": "numeric column",
        "categorical/text columns": "categorical/text column",
        "columns": "column",
        "rows": "row",
    }
    for plural, singular in singular_forms.items():
        line = re.sub(rf"\b1 {re.escape(plural)}\b", f"1 {singular}", line)
    return line


def build_html_report(
    results: list[OperationResult],
    original_df: pd.DataFrame,
    cleaned_df: pd.DataFrame,
    mode: str,
    operation_keys: list[str],
    options: dict[str, Any],
) -> str:
    """Build a standalone HTML report with grouped results and embedded charts."""
    run_operations = []
    for key in operation_keys:
        definition = OPERATIONS.get(key, {})
        run_operations.append(
            {
                "label": definition.get("label", key),
                "options": _format_operation_options(key, options),
            }
        )

    cleaning_operations = []
    analysis_operations = []
    skipped_operations = []
    cleaning_logs: list[str] = []
    duplicates_removed = 0
    previous_df = original_df
    plotlyjs_included = False

    for index, result in enumerate(results):
        key = operation_keys[index] if index < len(operation_keys) else ""
        definition = OPERATIONS.get(key, {})
        category = definition.get("category")
        for log_line in result.log:
            if category == "cleaning":
                cleaning_logs.append(_pluralize_log(log_line))

        if key == "remove_duplicates":
            duplicates_removed = max(0, len(previous_df) - len(result.df))

        rendered_figures = []
        for figure in result.figures:
            rendered_figures.append(_figure_html(figure, not plotlyjs_included))
            plotlyjs_included = True

        not_applicable = [
            note[len("Not applicable: "):]
            for note in result.notes
            if note.startswith("Not applicable: ")
        ]
        remaining_notes = [
            note for note in result.notes
            if not note.startswith("Not applicable: ")
        ]
        if not_applicable:
            for reason in not_applicable:
                skipped_operations.append(
                    {
                        "label": definition.get("label", result.title),
                        "reason": reason,
                    }
                )
        else:
            rendered_operation = {
                "title": result.title,
                "tables": [_table_preview(table) for table in result.tables],
                "figures": rendered_figures,
                "notes": remaining_notes,
            }
            if category == "cleaning":
                cleaning_operations.append(rendered_operation)
            elif category == "analysis":
                analysis_operations.append(rendered_operation)

        previous_df = result.df

    template = _ENVIRONMENT.from_string(_TEMPLATE)
    return template.render(
        mode=mode,
        run_operations=run_operations,
        before_rows=len(original_df),
        after_rows=len(cleaned_df),
        before_columns=len(original_df.columns),
        after_columns=len(cleaned_df.columns),
        before_missing=_missing_total(original_df),
        after_missing=_missing_total(cleaned_df),
        duplicates_removed=duplicates_removed,
        duplicates_removed_label=(
            "1 duplicate row"
            if duplicates_removed == 1
            else f"{duplicates_removed} duplicate rows"
        ),
        cleaning_logs=cleaning_logs,
        cleaning_operations=cleaning_operations,
        analysis_operations=analysis_operations,
        skipped_operations=skipped_operations,
    )


def cleaned_csv_bytes(cleaned_df: pd.DataFrame) -> bytes:
    """Serialize a cleaned dataframe to UTF-8 CSV bytes."""
    return cleaned_df.to_csv(index=False).encode("utf-8")
