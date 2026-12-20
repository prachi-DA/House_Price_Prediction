"""Advanced Data Analytics (EDA) page with interactive filters and PDF/CSV export."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from utils.charts import render_correlation_heatmap, render_histogram_chart
from utils.data_loader import load_dataset, load_metadata
from utils.report_generator import generate_dataset_analysis_pdf

df_raw = load_dataset()
meta = load_metadata()
ds_info = meta["dataset"]
target_col = ds_info["target_column"]
num_cols = ds_info["numeric_features"]
cat_cols = ds_info["categorical_features"]

st.caption(
    "Filter the dataset interactively to inspect distributions, correlations, missing values, "
    "duplicates, outliers, and export a Dataset Analysis Report."
)

# Interactive Filters Toolbar (never mutates original CSV)
with st.container(border=True):
    st.markdown("**Interactive dataset filters**")
    with st.grid(4, min_column_width=200, gap="medium"):
        loc_filter = st.multiselect(
            "Location",
            options=sorted(df_raw["Location"].unique().tolist()),
            default=sorted(df_raw["Location"].unique().tolist()),
            key="eda_filter_loc",
        )
        cond_filter = st.multiselect(
            "Condition",
            options=sorted(df_raw["Condition"].unique().tolist()),
            default=sorted(df_raw["Condition"].unique().tolist()),
            key="eda_filter_cond",
        )
        gar_filter = st.multiselect(
            "Garage",
            options=sorted(df_raw["Garage"].unique().tolist()),
            default=sorted(df_raw["Garage"].unique().tolist()),
            key="eda_filter_gar",
        )
        price_min = int(df_raw[target_col].min())
        price_max = int(df_raw[target_col].max())
        price_range = st.slider(
            "Price range ($)",
            min_value=price_min,
            max_value=price_max,
            value=(price_min, price_max),
            step=5000,
            key="eda_filter_price",
        )

df = df_raw[
    df_raw["Location"].isin(loc_filter or df_raw["Location"].unique())
    & df_raw["Condition"].isin(cond_filter or df_raw["Condition"].unique())
    & df_raw["Garage"].isin(gar_filter or df_raw["Garage"].unique())
    & df_raw[target_col].between(price_range[0], price_range[1])
].copy()

# Export buttons + active record count
with st.container(horizontal=True, vertical_alignment="center"):
    st.markdown(f"Showing **{len(df):,}** of **{len(df_raw):,}** records")
    with st.container(horizontal=True, horizontal_alignment="right", width="content"):
        st.download_button(
            "Export filtered CSV",
            data=df.to_csv(index=False).encode("utf-8"),
            file_name="filtered_house_prices.csv",
            mime="text/csv",
            icon=":material/download:",
        )
        st.download_button(
            "Dataset Analysis PDF",
            data=generate_dataset_analysis_pdf(df, meta),
            file_name="dataset_analysis_report.pdf",
            mime="application/pdf",
            icon=":material/picture_as_pdf:",
        )

if df.empty:
    st.warning("No records match the current filter criteria. Adjust the filters above.", icon=":material/warning:")
    st.stop()

# Tabs for Data Audit & Summary
tab_preview, tab_stats, tab_quality = st.tabs(
    ["Dataset preview", "Descriptive statistics", "Missing, duplicates & outliers"]
)

with tab_preview:
    n_rows = st.slider("Rows to display", 10, min(200, len(df)), min(25, len(df)), key="eda_rows_n")
    st.dataframe(
        df.head(n_rows),
        hide_index=True,
        width="stretch",
        alt="Filtered preview of the House Price Prediction dataset",
    )

with tab_stats:
    st.dataframe(
        df.drop(columns=ds_info["id_columns"])
        .describe(include="all")
        .round(2)
        .T.reset_index()
        .rename(columns={"index": "Feature"}),
        hide_index=True,
        width="stretch",
        alt="Descriptive statistics for the filtered dataset",
    )

with tab_quality:
    q1, q2, q3 = st.columns(3, gap="medium")
    with q1:
        st.metric("Missing values (total)", f"{int(df.isna().sum().sum())}", border=True)
    with q2:
        st.metric("Duplicate rows", f"{int(df.duplicated().sum())}", border=True)
    with q3:
        st.metric("Columns", f"{df.shape[1]}", border=True)

    qa, qb = st.columns(2, gap="medium")
    with qa:
        st.markdown("**Missing values per column**")
        miss_df = pd.DataFrame(
            {
                "Column": df.columns,
                "Missing": [int(df[c].isna().sum()) for c in df.columns],
                "Unique": [int(df[c].nunique()) for c in df.columns],
                "Dtype": [str(df[c].dtype) for c in df.columns],
            }
        )
        st.dataframe(miss_df, hide_index=True, width="stretch", alt="Missing values and data types per column")
    with qb:
        st.markdown("**Outlier audit (1.5 × IQR rule on full dataset)**")
        out_df = pd.DataFrame(
            [{"Feature": k, "IQR Outliers": v} for k, v in ds_info["outliers_iqr"].items()]
        )
        st.dataframe(out_df, hide_index=True, width="stretch", alt="IQR outlier count per numeric column")

# Charts Row 1: Correlation Heatmap & Target Distribution
col_l, col_r = st.columns(2, gap="medium")
with col_l:
    with st.container(border=True):
        st.subheader("Correlation heatmap")
        render_correlation_heatmap(
            df,
            [*num_cols, target_col],
            alt_text="Pearson correlation heatmap on filtered data",
            height=360,
        )

with col_r:
    with st.container(border=True):
        st.subheader("Target variable distribution (Price)")
        render_histogram_chart(
            df[target_col],
            title_col="Price bracket",
            count_col="Count",
            alt_text="Distribution of house prices in the filtered dataset",
            bins=15,
            height=360,
            is_currency=True,
        )

# Charts Row 2: Feature Distribution & Feature Relationships
col_d1, col_d2 = st.columns(2, gap="medium")
with col_d1:
    with st.container(border=True):
        st.subheader("Feature distribution")
        feat_choice = st.selectbox("Select numeric feature", num_cols, key="eda_feat_dist")
        render_histogram_chart(
            df[feat_choice],
            title_col=feat_choice,
            count_col="Count",
            alt_text=f"Distribution of {feat_choice}",
            bins=15,
            height=310,
            is_currency=False,
        )

with col_d2:
    with st.container(border=True):
        st.subheader("Feature relationship with Price")
        rel_feat = st.selectbox("Select feature to plot vs. Price", num_cols, key="eda_rel_feat")
        scatter_df = df[[rel_feat, target_col, "Location"]].copy()
        st.echarts_chart(
            {
                "tooltip": {"trigger": "item"},
                "grid": {"left": "14%", "right": "5%", "bottom": "14%", "top": "10%"},
                "dataset": {"source": scatter_df},
                "xAxis": {"type": "value", "name": rel_feat, "scale": True},
                "yAxis": {"type": "value", "name": "Price", "axisLabel": {"formatter": "dollar"}},
                "series": [
                    {
                        "type": "scatter",
                        "symbolSize": 5,
                        "itemStyle": {"opacity": 0.55},
                        "encode": {
                            "x": rel_feat,
                            "y": target_col,
                            "tooltip": [rel_feat, target_col, "Location"],
                        },
                    }
                ],
            },
            height=310,
            alt=f"Scatter plot of {rel_feat} versus {target_col}",
        )
