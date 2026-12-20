"""Model Performance & Evaluation page."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from utils.data_loader import load_metadata

meta = load_metadata()
metrics_list = meta["metrics"]
best_name = meta["best_model"]
best_metrics = next(m for m in metrics_list if m["model"] == best_name)
test_eval = meta["test_evaluation"]

st.caption(
    f"Reproducible evaluation on {meta['split']['test_rows']} held-out test records "
    f"(20% split, random_state={meta['split']['random_state']})."
)

# Top KPI row for best model
with st.grid(4, min_column_width=190, gap="medium"):
    st.metric("Selected best model", best_name, border=True, height="stretch")
    st.metric("Test MAE", f"${best_metrics['mae']:,.2f}", border=True, height="stretch")
    st.metric("Test RMSE", f"${best_metrics['rmse']:,.2f}", border=True, height="stretch")
    st.metric("Test R² Score", f"{best_metrics['r2']:.4f}", border=True, height="stretch")

# Model Comparison Table
with st.container(border=True):
    st.subheader("Algorithm comparison")
    comp_df = pd.DataFrame(metrics_list).rename(
        columns={
            "model": "Algorithm",
            "mae": "MAE ($)",
            "mse": "MSE",
            "rmse": "RMSE ($)",
            "r2": "R² Score",
            "cv_r2_mean": "5-Fold CV R²",
        }
    )
    st.dataframe(
        comp_df,
        hide_index=True,
        width="stretch",
        column_config={
            "MAE ($)": st.column_config.NumberColumn(format="$%,.2f"),
            "MSE": st.column_config.NumberColumn(format="%,.0f"),
            "RMSE ($)": st.column_config.NumberColumn(format="$%,.2f"),
            "R² Score": st.column_config.NumberColumn(format="%.4f"),
            "5-Fold CV R²": st.column_config.NumberColumn(format="%.4f"),
        },
        alt="Model evaluation metrics comparison across all trained regression algorithms",
    )

# Charts Row 1: Model RMSE comparison & Feature Importance
col1, col2 = st.columns(2, gap="medium")

with col1:
    with st.container(border=True):
        st.subheader("Model RMSE & MAE comparison")
        bar_df = pd.DataFrame(metrics_list)[["model", "rmse", "mae"]]
        bar_df["model"] = bar_df["model"].str.replace(" Regressor", "", regex=False).str.replace(" Regression", " Reg.", regex=False)
        st.echarts_chart(
            {
                "legend": {},
                "tooltip": {"trigger": "axis", "valueFormatter": "dollar"},
                "grid": {"left": "14%", "right": "5%", "bottom": "14%", "top": "14%"},
                "dataset": {"source": bar_df},
                "xAxis": {"type": "category", "axisLabel": {"fontSize": 11}},
                "yAxis": {"type": "value", "axisLabel": {"formatter": "dollar"}},
                "series": [
                    {"type": "bar", "name": "RMSE", "encode": {"x": "model", "y": "rmse"}},
                    {"type": "bar", "name": "MAE", "encode": {"x": "model", "y": "mae"}},
                ],
            },
            height=340,
            alt="RMSE and MAE comparison across all trained regression models",
        )

with col2:
    with st.container(border=True):
        st.subheader("Feature importance")
        imp_source = st.segmented_control(
            "Importance source",
            options=["Best model", "Random Forest"],
            default="Best model",
            required=True,
            key="perf_imp_source",
            label_visibility="collapsed",
        )
        imp_key = "best_model" if imp_source == "Best model" else "random_forest"
        imp_df = pd.DataFrame(meta["feature_importance"][imp_key]).head(10).iloc[::-1]
        imp_df["importance_pct"] = (imp_df["importance"] * 100).round(2)
        st.echarts_chart(
            {
                "tooltip": {"trigger": "axis"},
                "grid": {"left": "28%", "right": "8%", "bottom": "10%", "top": "8%"},
                "dataset": {"source": imp_df},
                "xAxis": {"type": "value", "name": "Relative %"},
                "yAxis": {"type": "category"},
                "series": [
                    {
                        "type": "bar",
                        "name": "Importance (%)",
                        "encode": {"x": "importance_pct", "y": "feature"},
                    }
                ],
            },
            height=310,
            alt=f"Top feature importances from {imp_source}",
        )

# Charts Row 2: Actual vs Predicted & Residuals
col3, col4 = st.columns(2, gap="medium")

y_true = np.array(test_eval["y_test"], dtype=float)
y_pred = np.array(test_eval["y_pred_best"], dtype=float)
residuals = y_true - y_pred
abs_errors = np.abs(residuals)

with col3:
    with st.container(border=True):
        st.subheader("Actual vs. predicted prices")
        st.caption(f"Held-out test predictions for {best_name}")
        avp_df = pd.DataFrame({"Actual": y_true, "Predicted": y_pred})
        min_v = float(min(y_true.min(), y_pred.min()))
        max_v = float(max(y_true.max(), y_pred.max()))
        st.echarts_chart(
            {
                "tooltip": {"trigger": "item"},
                "grid": {"left": "14%", "right": "5%", "bottom": "14%", "top": "10%"},
                "dataset": {"source": avp_df},
                "xAxis": {
                    "type": "value",
                    "name": "Actual ($)",
                    "min": round(min_v, -4),
                    "max": round(max_v, -4),
                    "axisLabel": {"formatter": "dollar"},
                },
                "yAxis": {
                    "type": "value",
                    "name": "Predicted ($)",
                    "axisLabel": {"formatter": "dollar"},
                },
                "series": [
                    {
                        "type": "scatter",
                        "symbolSize": 6,
                        "itemStyle": {"opacity": 0.65},
                        "encode": {"x": "Actual", "y": "Predicted"},
                    }
                ],
            },
            height=340,
            alt="Scatter plot of actual versus predicted house prices on the test set",
        )

with col4:
    with st.container(border=True):
        st.subheader("Residual error distribution")
        st.caption("Distribution of prediction errors (Actual − Predicted)")
        counts, edges = np.histogram(residuals, bins=16)
        res_df = pd.DataFrame(
            {
                "Error bracket": [f"${int(edges[i] / 1000)}k" for i in range(len(counts))],
                "Count": counts.astype(int),
            }
        )
        st.echarts_chart(
            {
                "tooltip": {"trigger": "axis"},
                "grid": {"left": "10%", "right": "4%", "bottom": "18%", "top": "10%"},
                "dataset": {"source": res_df},
                "xAxis": {"type": "category", "axisLabel": {"rotate": 35, "fontSize": 10}},
                "yAxis": {"type": "value", "name": "Test samples"},
                "series": [{"type": "bar", "encode": {"x": "Error bracket", "y": "Count"}}],
            },
            height=340,
            alt="Histogram of residual prediction errors on the test set",
        )

# Prediction Error Analysis Summary
with st.container(border=True):
    st.subheader("Prediction error analysis")
    with st.grid(4, min_column_width=190, gap="medium"):
        st.metric("Mean residual", f"${np.mean(residuals):+,.2f}", border=True, height="stretch")
        st.metric("Median absolute error", f"${np.median(abs_errors):,.2f}", border=True, height="stretch")
        st.metric("90th percentile error", f"${np.percentile(abs_errors, 90):,.2f}", border=True, height="stretch")
        st.metric("Residual std dev", f"${np.std(residuals):,.2f}", border=True, height="stretch")
