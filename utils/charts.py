"""Reusable ECharts configuration builders for consistent analytics visuals."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st


def render_histogram_chart(
    series: pd.Series,
    title_col: str,
    count_col: str,
    alt_text: str,
    bins: int = 16,
    height: int = 330,
    is_currency: bool = False,
) -> None:
    """Render a histogram bar chart using Apache ECharts."""
    counts, edges = np.histogram(series.dropna(), bins=bins)
    if is_currency:
        labels = [f"${int(edges[i] / 1000)}k–${int(edges[i + 1] / 1000)}k" for i in range(len(counts))]
    else:
        labels = [f"{int(edges[i])}–{int(edges[i + 1])}" for i in range(len(counts))]
    hist_df = pd.DataFrame({title_col: labels, count_col: counts.astype(int)})
    st.echarts_chart(
        {
            "tooltip": {"trigger": "axis"},
            "grid": {"left": "4%", "right": "4%", "bottom": "14%", "top": "10%", "containLabel": True},
            "dataset": {"source": hist_df},
            "xAxis": {"type": "category", "axisLabel": {"rotate": 35, "fontSize": 10}},
            "yAxis": {"type": "value", "name": count_col},
            "series": [
                {
                    "type": "bar",
                    "name": count_col,
                    "encode": {"x": title_col, "y": count_col},
                }
            ],
        },
        height=height,
        alt=alt_text,
    )


def render_correlation_heatmap(
    df: pd.DataFrame, cols: list[str], alt_text: str, height: int = 360
) -> None:
    """Render a Pearson correlation heatmap using Apache ECharts."""
    corr = df[cols].corr().round(3)
    heatmap_data = [
        [j, i, float(corr.loc[r_name, c_name])]
        for i, r_name in enumerate(cols)
        for j, c_name in enumerate(cols)
    ]
    st.echarts_chart(
        {
            "tooltip": {"position": "top"},
            "grid": {"height": "65%", "top": "8%", "left": "6%", "right": "6%", "containLabel": True},
            "xAxis": {
                "type": "category",
                "data": cols,
                "splitArea": {"show": True},
                "axisLabel": {"rotate": 30, "fontSize": 11},
            },
            "yAxis": {
                "type": "category",
                "data": cols,
                "splitArea": {"show": True},
                "axisLabel": {"fontSize": 11},
            },
            "visualMap": {
                "min": -1,
                "max": 1,
                "calculable": True,
                "orient": "horizontal",
                "left": "center",
                "bottom": "2%",
                "inRange": {"color": ["#ef4444", "#1e293b", "#3b82f6"]},
            },
            "series": [
                {
                    "name": "Correlation",
                    "type": "heatmap",
                    "data": heatmap_data,
                    "label": {"show": True, "fontSize": 10},
                }
            ],
        },
        height=height,
        alt=alt_text,
    )

