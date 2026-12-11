"""Reusable Plotly chart helpers for AutoEDA."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go


def histogram(series: pd.Series, title: str, sample_size: int = 50_000) -> go.Figure:
    """Create a histogram, sampling only the values sent to Plotly."""
    values = pd.to_numeric(series, errors="coerce").dropna()
    if len(values) > sample_size:
        values = values.sample(n=sample_size, random_state=42)

    figure = go.Figure(go.Histogram(x=values, name=series.name))
    figure.update_layout(
        title=title,
        xaxis_title=str(series.name),
        yaxis_title="Count",
        template="plotly_white",
    )
    return figure


def bar_chart(
    series: pd.Series,
    title: str,
    top_categories: int = 20,
) -> go.Figure:
    """Create a bar chart for the most frequent category values."""
    counts = series.dropna().astype(str).value_counts().head(top_categories)
    figure = go.Figure(
        go.Bar(
            x=counts.index.tolist(),
            y=counts.to_numpy(),
            name=str(series.name),
        )
    )
    figure.update_layout(
        title=title,
        xaxis_title=str(series.name),
        yaxis_title="Count",
        template="plotly_white",
    )
    return figure


def correlation_heatmap(
    correlation: pd.DataFrame,
    title: str = "Correlation heatmap",
) -> go.Figure:
    """Create a Plotly heatmap from a correlation matrix."""
    values = correlation.to_numpy(dtype=float)
    figure = go.Figure(
        go.Heatmap(
            z=np.nan_to_num(values, nan=0.0),
            x=correlation.columns.tolist(),
            y=correlation.index.tolist(),
            zmin=-1,
            zmax=1,
            colorscale="RdBu",
            colorbar={"title": "Correlation"},
        )
    )
    figure.update_layout(
        title=title,
        template="plotly_white",
        xaxis={"side": "bottom"},
        yaxis={"autorange": "reversed"},
    )
    return figure
