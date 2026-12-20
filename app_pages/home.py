"""Advanced Home Dashboard page."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from utils.charts import render_correlation_heatmap, render_histogram_chart
from utils.data_loader import load_dataset, load_metadata

df = load_dataset()
meta = load_metadata()
ds_info = meta["dataset"]
target_col = ds_info["target_column"]
stats = ds_info["target_stats"]
best_name = meta["best_model"]
best_metrics = next(m for m in meta["metrics"] if m["model"] == best_name)

# Welcome & Overview Banner
with st.container(border=True):
    st.markdown("### Real Estate Valuation & Predictive Analytics Platform")
    st.markdown(
        "Welcome to the **House Price Prediction System**. This platform combines "
        "automated data auditing, multi-algorithm Machine Learning benchmarking, "
        "Explainable AI (XAI), and persistent valuation tracking on the "
        f"**{ds_info['filename']}** ({ds_info['rows']:,} residential properties)."
    )

# KPI Row 1
with st.grid(4, min_column_width=190, gap="medium"):
    st.metric(
        "Total properties",
        f"{ds_info['rows']:,}",
        border=True,
        height="stretch",
        help="Total property records in the dataset.",
    )
    st.metric(
        "Average house price",
        f"${stats['mean']:,.0f}",
        border=True,
        height="stretch",
        help=f"Median: ${stats['median']:,.0f}",
    )
    st.metric(
        "Minimum house price",
        f"${stats['min']:,.0f}",
        border=True,
        height="stretch",
    )
    st.metric(
        "Maximum house price",
        f"${stats['max']:,.0f}",
        border=True,
        height="stretch",
    )

# KPI Row 2
with st.grid(4, min_column_width=190, gap="medium"):
    st.metric(
        "Model features",
        f"{len(ds_info['feature_columns'])}",
        border=True,
        height="stretch",
        help=(
            f"{len(ds_info['numeric_features'])} numeric + "
            f"{len(ds_info['categorical_features'])} categorical"
        ),
    )
    st.metric(
        "Best ML model",
        best_name.replace(" Regressor", "").replace(" Regression", " Reg."),
        border=True,
        height="stretch",
        help=f"Full name: {best_name}",
    )
    st.metric(
        "Model R² score",
        f"{best_metrics['r2']:.4f}",
        border=True,
        height="stretch",
        help=f"Test RMSE: ${best_metrics['rmse']:,.2f} | MAE: ${best_metrics['mae']:,.2f}",
    )
    st.metric(
        "Data quality (missing / dup)",
        f"{ds_info['missing_values_total']} / {ds_info['duplicate_rows']}",
        border=True,
        height="stretch",
        help="Zero missing values and zero duplicate records.",
    )

# Visualizations Row 1: Price Distribution & Category Comparison
col1, col2 = st.columns(2, gap="medium")

with col1:
    with st.container(border=True):
        st.subheader("House price distribution")
        st.caption("Frequency of properties across 16 price brackets")
        render_histogram_chart(
            df[target_col],
            title_col="Price bracket",
            count_col="Properties",
            alt_text="Histogram of house prices across 16 brackets",
            bins=16,
            height=330,
            is_currency=True,
        )

with col2:
    with st.container(border=True):
        st.subheader("Property price comparison by category")
        cat_choice = st.segmented_control(
            "Group by category",
            options=ds_info["categorical_features"],
            default=ds_info["categorical_features"][0],
            required=True,
            key="home_cat_choice",
            label_visibility="collapsed",
        )
        cat_df = (
            df.groupby(cat_choice, as_index=False)[target_col]
            .agg(Mean="mean", Median="median", Count="count")
            .sort_values("Mean", ascending=False)
            .round(0)
        )
        st.echarts_chart(
            {
                "legend": {},
                "tooltip": {"trigger": "axis", "valueFormatter": "dollar"},
                "grid": {"left": "4%", "right": "4%", "bottom": "8%", "top": "14%", "containLabel": True},
                "dataset": {"source": cat_df},
                "xAxis": {"type": "category"},
                "yAxis": {"type": "value", "axisLabel": {"formatter": "dollar"}},
                "series": [
                    {"type": "bar", "name": "Mean price", "encode": {"x": cat_choice, "y": "Mean"}},
                    {"type": "bar", "name": "Median price", "encode": {"x": cat_choice, "y": "Median"}},
                ],
            },
            height=295,
            alt=f"Mean and median house price comparison by {cat_choice}",
        )

# Visualizations Row 2: Correlation Heatmap & Dataset Insights
col3, col4 = st.columns([1.3, 1], gap="medium")

with col3:
    with st.container(border=True):
        st.subheader("Feature correlation heatmap")
        st.caption("Pearson correlation among numerical attributes and Price")
        corr_cols = [*ds_info["numeric_features"], target_col]
        render_correlation_heatmap(
            df,
            corr_cols,
            alt_text="Pearson correlation heatmap of numerical features and Price",
            height=350,
        )

with col4:
    with st.container(border=True):
        st.subheader("Dataset insights")
        st.caption("Key statistical observations from the actual dataset")
        corr_series = (
            df[ds_info["numeric_features"]]
            .corrwith(df[target_col])
            .abs()
            .sort_values(ascending=False)
        )
        top_corr_feat = corr_series.index[0]
        top_corr_val = float(df[top_corr_feat].corr(df[target_col]))
        top_loc = df.groupby("Location")[target_col].mean().idxmax()
        top_loc_val = float(df.groupby("Location")[target_col].mean().max())

        st.markdown(
            f"- **Price Spread:** Properties span from **${stats['min']:,.0f}** to "
            f"**${stats['max']:,.0f}** (std dev **${stats['std']:,.0f}**).\n"
            f"- **Strongest Linear Numeric Signal:** `{top_corr_feat}` (r = `{top_corr_val:+.4f}`).\n"
            f"- **Highest-Value Location Tier:** `{top_loc}` averaging **${top_loc_val:,.0f}**.\n"
            f"- **Selected Model:** `{best_name}` achieved the lowest test RMSE "
            f"(**${best_metrics['rmse']:,.2f}**) across 5 benchmarked algorithms.\n"
            f"- **Data Integrity:** {ds_info['missing_values_total']} missing values and "
            f"{ds_info['duplicate_rows']} duplicates across {ds_info['rows']:,} rows."
        )
        with st.container(horizontal=True):
            st.page_link("app_pages/prediction.py", label="Predict price", icon=":material/real_estate_agent:")
            st.page_link("app_pages/explainable_ai.py", label="Explainable AI", icon=":material/psychology:")
