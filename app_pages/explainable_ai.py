"""Explainable AI (XAI) page — global drivers, top 5 factors, and local explanation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from utils.data_loader import load_dataset, load_metadata, load_model
from utils.ml_utils import compute_feature_contributions

meta = load_metadata()
model = load_model()
df = load_dataset()
best_name = meta["best_model"]
schema = meta["feature_schema"]
feature_cols = meta["dataset"]["feature_columns"]

st.caption(
    f"Inspect how **{best_name}** and tree ensembles weigh property attributes globally "
    "and for individual predictions. All values are derived directly from the trained pipeline."
)

# Section 1: Global Feature Importance & Top 5 Factors
col_g1, col_g2 = st.columns([1.25, 1], gap="medium")

with col_g1:
    with st.container(border=True):
        st.subheader("Global feature importance")
        source_choice = st.segmented_control(
            "Model perspective",
            options=["Best model", "Random Forest"],
            default="Best model",
            required=True,
            key="xai_imp_source",
            label_visibility="collapsed",
        )
        imp_key = "best_model" if source_choice == "Best model" else "random_forest"
        imp_df = pd.DataFrame(meta["feature_importance"][imp_key])
        imp_df["importance_pct"] = (imp_df["importance"] * 100).round(2)
        plot_df = imp_df.head(12).iloc[::-1]

        st.echarts_chart(
            {
                "tooltip": {"trigger": "axis"},
                "grid": {"left": "30%", "right": "8%", "bottom": "10%", "top": "8%"},
                "dataset": {"source": plot_df},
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
            height=360,
            alt=f"Global feature importance bar chart from {source_choice}",
        )

with col_g2:
    with st.container(border=True):
        st.subheader("Top 5 factors affecting prices")
        st.caption(f"Highest-magnitude encoded predictors in {best_name}")
        top5 = imp_df.head(5).copy()
        top5["Rank"] = range(1, len(top5) + 1)
        top5["Share (%)"] = (top5["importance"] * 100).round(2)
        st.dataframe(
            top5[["Rank", "feature", "Share (%)"]].rename(columns={"feature": "Feature"}),
            hide_index=True,
            width="stretch",
            alt="Top 5 factors affecting house prices",
        )

        # Show signed linear coefficients if the best model is linear
        estimator = model.named_steps["model"]
        if hasattr(estimator, "coef_"):
            st.markdown("**Signed standardized model coefficients**")
            preprocessor = model.named_steps["preprocessor"]
            names = [n.split("__", 1)[-1] for n in preprocessor.get_feature_names_out()]
            coef_df = pd.DataFrame(
                {
                    "Predictor": names,
                    "Coefficient ($)": np.round(estimator.coef_, 2),
                }
            ).sort_values("Coefficient ($)", ascending=False)
            st.dataframe(
                coef_df,
                hide_index=True,
                height=190,
                width="stretch",
                alt="Signed coefficients showing positive and negative price drivers",
            )

# Section 2: Local Per-Prediction Explanation
with st.container(border=True):
    st.subheader("Local prediction explanation (why did the model predict this price?)")
    st.caption(
        "Adjust a property's attributes or pick a sample row from the dataset to see positive "
        "and negative feature contributions relative to the model baseline."
    )

    sample_idx = st.slider(
        "Select a dataset property index to explain",
        min_value=0,
        max_value=len(df) - 1,
        value=0,
        key="xai_sample_idx",
    )
    sample_row = df.iloc[[sample_idx]][feature_cols]
    actual_price = float(df.iloc[sample_idx][meta["dataset"]["target_column"]])
    pred_price = float(model.predict(sample_row)[0])

    k1, k2, k3 = st.columns(3, gap="medium")
    with k1:
        st.metric("Actual dataset price", f"${actual_price:,.2f}", border=True)
    with k2:
        st.metric("Model predicted price", f"${pred_price:,.2f}", border=True)
    with k3:
        err = actual_price - pred_price
        st.metric("Prediction error (Actual − Pred)", f"${err:+,.2f}", border=True)

    local_contrib = compute_feature_contributions(model, sample_row, feature_cols)
    if not local_contrib.empty:
        c_left, c_right = st.columns([1.2, 1], gap="medium")
        with c_left:
            chart_local = local_contrib.iloc[::-1].copy()
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis", "valueFormatter": "dollar"},
                    "grid": {"left": "24%", "right": "8%", "bottom": "12%", "top": "8%"},
                    "dataset": {"source": chart_local},
                    "xAxis": {"type": "value", "axisLabel": {"formatter": "dollar"}},
                    "yAxis": {"type": "category"},
                    "series": [
                        {
                            "type": "bar",
                            "name": "Contribution ($)",
                            "encode": {"x": "Contribution ($)", "y": "Feature"},
                        }
                    ],
                },
                height=320,
                alt="Signed positive and negative feature contributions for the selected property",
            )
        with c_right:
            st.dataframe(
                local_contrib[["Feature", "Input Value", "Contribution ($)", "Direction"]],
                hide_index=True,
                width="stretch",
                alt="Feature contribution breakdown table for the selected property",
            )

