"""Advanced House Price Prediction page with validation, reset, XAI, history & PDF export."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from utils.data_loader import load_metadata, load_model
from utils.history_db import save_prediction
from utils.ml_utils import predict_with_details
from utils.report_generator import generate_prediction_pdf

meta = load_metadata()
model = load_model()
schema = meta["feature_schema"]
feature_cols = meta["dataset"]["feature_columns"]
target_stats = meta["dataset"]["target_stats"]
best_name = meta["best_model"]


def _init_defaults() -> None:
    for col in feature_cols:
        key = f"pred_{col}"
        if key not in st.session_state:
            info = schema[col]
            st.session_state[key] = info["median"] if info["kind"] == "numeric" else info["default"]


def _reset_form() -> None:
    for col in feature_cols:
        info = schema[col]
        st.session_state[f"pred_{col}"] = info["median"] if info["kind"] == "numeric" else info["default"]
    st.session_state.pop("last_prediction_result", None)
    st.session_state.pop("last_prediction_inputs", None)


_init_defaults()

st.caption(
    f"Configure property specifications below. Predictions are computed live using the "
    f"trained **{best_name}** pipeline (`models/best_model.pkl`) and automatically logged to Prediction History."
)

col_form, col_result = st.columns([1.2, 1], gap="large")

with col_form:
    with st.container(border=True):
        header_l, header_r = st.columns([3, 1], vertical_alignment="center")
        with header_l:
            st.subheader("Property configuration")
        with header_r:
            st.button(
                "Reset form",
                icon=":material/restart_alt:",
                type="secondary",
                on_click=_reset_form,
                width="stretch",
            )

        with st.form("prediction_form"):
            inputs: dict[str, object] = {}
            num_features = [c for c in feature_cols if schema[c]["kind"] == "numeric"]
            cat_features = [c for c in feature_cols if schema[c]["kind"] == "categorical"]

            st.markdown("**1. Structural & numeric attributes**")
            c1, c2 = st.columns(2, gap="medium")
            for idx, col_name in enumerate(num_features):
                info = schema[col_name]
                target_col = c1 if idx % 2 == 0 else c2
                with target_col:
                    if col_name == "Area":
                        inputs[col_name] = st.slider(
                            "Area (sq ft)",
                            min_value=int(info["min"]),
                            max_value=int(info["max"]),
                            step=10,
                            key=f"pred_{col_name}",
                            help=f"Valid range: {info['min']:,} – {info['max']:,} sq ft",
                        )
                    elif info["is_int"]:
                        inputs[col_name] = st.number_input(
                            col_name,
                            min_value=int(info["min"]),
                            max_value=int(info["max"]),
                            step=1,
                            key=f"pred_{col_name}",
                            help=f"Dataset range: {info['min']:,} to {info['max']:,}",
                        )
                    else:
                        inputs[col_name] = st.number_input(
                            col_name,
                            min_value=float(info["min"]),
                            max_value=float(info["max"]),
                            step=1.0,
                            key=f"pred_{col_name}",
                        )

            st.divider()
            st.markdown("**2. Location, condition & amenities**")
            c3, c4 = st.columns(2, gap="medium")
            for idx, col_name in enumerate(cat_features):
                info = schema[col_name]
                target_col = c3 if idx % 2 == 0 else c4
                with target_col:
                    inputs[col_name] = st.selectbox(
                        col_name,
                        options=info["options"],
                        key=f"pred_{col_name}",
                    )

            submitted = st.form_submit_button(
                "Predict Price",
                type="primary",
                icon=":material/calculate:",
                width="stretch",
            )

# Validate inputs & execute prediction
validation_errors: list[str] = []
for col_name, val in inputs.items():
    info = schema[col_name]
    if info["kind"] == "numeric":
        if val is None or float(val) < float(info["min"]) or float(val) > float(info["max"]):
            validation_errors.append(
                f"{col_name} must be between {info['min']} and {info['max']}."
            )

if submitted and not validation_errors:
    try:
        res = predict_with_details(model, inputs, feature_cols, meta)
        save_prediction(inputs, res["predicted_price"], best_name)
        st.session_state["last_prediction_result"] = res
        st.session_state["last_prediction_inputs"] = dict(inputs)
    except Exception as exc:
        st.error(f"Prediction failed: {exc}", icon=":material/error:")
elif "last_prediction_result" not in st.session_state and not validation_errors:
    # Initial view using default values (does not write to DB until user submits)
    st.session_state["last_prediction_result"] = predict_with_details(
        model, inputs, feature_cols, meta
    )
    st.session_state["last_prediction_inputs"] = dict(inputs)

with col_result:
    with st.container(border=True):
        st.subheader("Property valuation result")
        if validation_errors:
            for err in validation_errors:
                st.error(err, icon=":material/error:")
        else:
            res = st.session_state["last_prediction_result"]
            used_inputs = st.session_state["last_prediction_inputs"]
            pred_price = res["predicted_price"]
            diff_mean = pred_price - target_stats["mean"]
            pct_diff = (diff_mean / target_stats["mean"]) * 100

            if submitted:
                st.success(
                    "Valuation computed and saved to Prediction History.",
                    icon=":material/check_circle:",
                )

            st.metric(
                "Predicted house price",
                f"${pred_price:,.2f}",
                delta=f"{pct_diff:+.1f}% vs. dataset mean",
                border=True,
            )

            st.info(
                f"**Approximate Estimate Range (±1 Test MAE):** "
                f"`${res['approx_low']:,.0f}` – `${res['approx_high']:,.0f}`  \n"
                "Note: This range is an approximate statistical spread based on the "
                "model's held-out test MAE, not a guaranteed market appraisal.",
                icon=":material/info:",
            )

            # Top factors affecting this prediction
            contrib_df = res["contributions"]
            if not contrib_df.empty:
                st.markdown("**Top factors affecting this prediction**")
                top_3 = contrib_df.head(3)
                for _, row in top_3.iterrows():
                    st.markdown(
                        f"- **{row['Feature']}** (`{row['Input Value']}`): "
                        f"`${row['Contribution ($)']:+,.2f}` ({row['Direction']})"
                    )

            with st.expander("Property input summary", expanded=False):
                summary_df = pd.DataFrame(
                    {
                        "Feature": list(used_inputs.keys()),
                        "Value": [str(v) for v in used_inputs.values()],
                    }
                )
                st.dataframe(
                    summary_df,
                    hide_index=True,
                    width="stretch",
                    alt="Summary of property features used for prediction",
                )

            # Downloadable reports (PDF & CSV)
            pdf_bytes = generate_prediction_pdf(used_inputs, res, best_name)
            csv_bytes = res["input_df"].assign(Predicted_Price=round(pred_price, 2)).to_csv(index=False).encode("utf-8")
            dl1, dl2 = st.columns(2, gap="small")
            with dl1:
                st.download_button(
                    "Download PDF report",
                    data=pdf_bytes,
                    file_name="property_valuation_report.pdf",
                    mime="application/pdf",
                    icon=":material/picture_as_pdf:",
                    width="stretch",
                )
            with dl2:
                st.download_button(
                    "Download CSV",
                    data=csv_bytes,
                    file_name="property_prediction.csv",
                    mime="text/csv",
                    icon=":material/download:",
                    width="stretch",
                )
