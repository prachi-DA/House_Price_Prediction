"""Property Comparison page — compare multiple property configurations side-by-side."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from utils.data_loader import load_metadata, load_model
from utils.ml_utils import predict_with_details

meta = load_metadata()
model = load_model()
schema = meta["feature_schema"]
feature_cols = meta["dataset"]["feature_columns"]
best_name = meta["best_model"]

st.caption(
    f"Configure two or three properties below to compare their predicted prices, "
    f"feature differences, and model-based valuations using **{best_name}**."
)

num_props = st.segmented_control(
    "Number of properties to compare",
    options=[2, 3],
    default=2,
    required=True,
    key="cmp_num_props",
)

cols = st.columns(num_props, gap="medium")
configs: list[dict[str, object]] = []
results: list[dict[str, object]] = []

presets = [
    {"Area": 1800, "Bedrooms": 2, "Bathrooms": 2, "Floors": 1, "YearBuilt": 1995, "Location": "Urban", "Condition": "Good", "Garage": "No"},
    {"Area": 3400, "Bedrooms": 4, "Bathrooms": 3, "Floors": 2, "YearBuilt": 2012, "Location": "Suburban", "Condition": "Excellent", "Garage": "Yes"},
    {"Area": 2600, "Bedrooms": 3, "Bathrooms": 2, "Floors": 2, "YearBuilt": 1980, "Location": "Downtown", "Condition": "Fair", "Garage": "Yes"},
]

for idx, col_container in enumerate(cols):
    preset = presets[idx]
    with col_container:
        with st.container(border=True):
            st.subheader(f"Property {chr(65 + idx)}")
            cfg: dict[str, object] = {}
            for feat in feature_cols:
                info = schema[feat]
                default_val = preset.get(feat, info["median"] if info["kind"] == "numeric" else info["default"])
                if info["kind"] == "numeric":
                    cfg[feat] = st.number_input(
                        feat,
                        min_value=int(info["min"]) if info["is_int"] else float(info["min"]),
                        max_value=int(info["max"]) if info["is_int"] else float(info["max"]),
                        value=int(default_val) if info["is_int"] else float(default_val),
                        step=1 if info["is_int"] else 1.0,
                        key=f"cmp_{idx}_{feat}",
                    )
                else:
                    opt_idx = info["options"].index(str(default_val)) if str(default_val) in info["options"] else 0
                    cfg[feat] = st.selectbox(
                        feat,
                        options=info["options"],
                        index=opt_idx,
                        key=f"cmp_{idx}_{feat}",
                    )
            configs.append(cfg)
            res = predict_with_details(model, cfg, feature_cols, meta)
            results.append(res)

# Valuation Comparison Cards
st.subheader("Model-based valuation comparison")
metric_cols = st.columns(num_props, gap="medium")
base_price = float(results[0]["predicted_price"])

for idx, mcol in enumerate(metric_cols):
    price = float(results[idx]["predicted_price"])
    diff = price - base_price
    with mcol:
        if idx == 0:
            st.metric(
                f"Property {chr(65 + idx)} valuation",
                f"${price:,.2f}",
                border=True,
                help=f"Approx. range (±1 MAE): ${results[idx]['approx_low']:,.0f} – ${results[idx]['approx_high']:,.0f}",
            )
        else:
            st.metric(
                f"Property {chr(65 + idx)} valuation",
                f"${price:,.2f}",
                delta=f"${diff:+,.2f} vs. Property A",
                border=True,
                help=f"Approx. range (±1 MAE): ${results[idx]['approx_low']:,.0f} – ${results[idx]['approx_high']:,.0f}",
            )

# Comparison Chart & Feature Diff Table
c_left, c_right = st.columns([1, 1.25], gap="medium")

with c_left:
    with st.container(border=True):
        st.subheader("Predicted price chart")
        chart_df = pd.DataFrame(
            {
                "Property": [f"Property {chr(65 + i)}" for i in range(num_props)],
                "Predicted Price": [round(float(r["predicted_price"]), 2) for r in results],
            }
        )
        st.echarts_chart(
            {
                "tooltip": {"trigger": "axis", "valueFormatter": "dollar"},
                "grid": {"left": "16%", "right": "6%", "bottom": "12%", "top": "10%"},
                "dataset": {"source": chart_df},
                "xAxis": {"type": "category"},
                "yAxis": {"type": "value", "axisLabel": {"formatter": "dollar"}},
                "series": [
                    {
                        "type": "bar",
                        "name": "Predicted Price",
                        "encode": {"x": "Property", "y": "Predicted Price"},
                    }
                ],
            },
            height=320,
            alt="Bar chart comparing predicted house prices across configured properties",
        )

with c_right:
    with st.container(border=True):
        st.subheader("Feature-by-feature differences")
        comp_rows = []
        for feat in feature_cols:
            row = {"Feature": feat}
            vals = []
            for idx in range(num_props):
                v = configs[idx][feat]
                row[f"Property {chr(65 + idx)}"] = str(v)
                vals.append(str(v))
            row["Differs?"] = "Yes" if len(set(vals)) > 1 else "No"
            comp_rows.append(row)
        comp_rows.append(
            {
                "Feature": "Predicted Price ($)",
                **{f"Property {chr(65 + idx)}": f"${results[idx]['predicted_price']:,.2f}" for idx in range(num_props)},
                "Differs?": "—",
            }
        )
        st.dataframe(
            pd.DataFrame(comp_rows),
            hide_index=True,
            width="stretch",
            alt="Side-by-side comparison of property features and predicted prices",
        )

