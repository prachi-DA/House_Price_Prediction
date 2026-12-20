"""Prediction History page backed by SQLite."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from utils.history_db import clear_predictions, delete_prediction, fetch_predictions

st.caption(
    "Persistent local log of property valuations stored in SQLite (`data/prediction_history.db`). "
    "Search, filter, delete individual entries, or export your history as CSV."
)

history_df = fetch_predictions()

if history_df.empty:
    with st.container(border=True):
        st.info(
            "No saved predictions yet. Go to **House price prediction** and click **Predict Price** "
            "to log your first valuation.",
            icon=":material/history:",
        )
        st.page_link(
            "app_pages/prediction.py",
            label="Go to House Price Prediction",
            icon=":material/real_estate_agent:",
        )
    st.stop()

# Search & Filter Controls
with st.container(border=True):
    c1, c2, c3 = st.columns([1.4, 1, 1], gap="medium")
    with c1:
        search_q = st.text_input(
            "Search history (location, condition, model, date)",
            placeholder="e.g. Suburban, Excellent, 2026-12-20",
            key="hist_search",
        )
    with c2:
        loc_opts = ["All"] + sorted(history_df["Location"].dropna().astype(str).unique().tolist()) if "Location" in history_df.columns else ["All"]
        loc_sel = st.selectbox("Filter by Location", loc_opts, key="hist_loc")
    with c3:
        min_p = float(history_df["Predicted Price ($)"].min())
        max_p = float(history_df["Predicted Price ($)"].max())
        if min_p < max_p:
            p_range = st.slider(
                "Predicted price range ($)",
                min_value=int(min_p),
                max_value=int(max_p) + 1,
                value=(int(min_p), int(max_p) + 1),
                key="hist_price_range",
            )
        else:
            p_range = (int(min_p), int(max_p) + 1)

filtered = history_df.copy()
if loc_sel != "All" and "Location" in filtered.columns:
    filtered = filtered[filtered["Location"].astype(str) == loc_sel]
filtered = filtered[filtered["Predicted Price ($)"].between(p_range[0], p_range[1])]
if search_q.strip():
    q = search_q.strip().lower()
    mask = filtered.astype(str).apply(lambda col: col.str.lower().str.contains(q, na=False)).any(axis=1)
    filtered = filtered[mask]

# Summary metrics
m1, m2, m3 = st.columns(3, gap="medium")
with m1:
    st.metric("Matching predictions", f"{len(filtered):,}", border=True)
with m2:
    avg_val = float(filtered["Predicted Price ($)"].mean()) if not filtered.empty else 0.0
    st.metric("Average predicted price", f"${avg_val:,.2f}", border=True)
with m3:
    st.download_button(
        "Export history CSV",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name="prediction_history.csv",
        mime="text/csv",
        icon=":material/download:",
        width="stretch",
    )

# History Table
with st.container(border=True):
    st.subheader("Saved prediction records")
    st.dataframe(
        filtered,
        hide_index=True,
        width="stretch",
        column_config={
            "Predicted Price ($)": st.column_config.NumberColumn(format="$%,.2f"),
        },
        alt="Table of saved house price predictions with timestamps and input features",
    )

# Delete / Clear Management
st.subheader("Manage history")
d_col1, d_col2 = st.columns(2, gap="medium")

with d_col1:
    with st.container(border=True):
        st.markdown("**Delete a specific entry**")
        id_options = history_df["ID"].tolist()
        del_id = st.selectbox("Select Prediction ID to delete", id_options, key="hist_del_id")
        if st.button("Delete selected entry", icon=":material/delete:", type="secondary"):
            delete_prediction(int(del_id))
            st.success(f"Deleted prediction ID #{del_id}.", icon=":material/check_circle:")
            st.rerun()

with d_col2:
    with st.container(border=True):
        st.markdown("**Clear all history**")
        confirm_clear = st.checkbox(
            "Confirm permanent deletion of all saved prediction records",
            key="hist_confirm_clear",
        )
        if st.button(
            "Clear all history",
            icon=":material/delete_forever:",
            type="primary",
            disabled=not confirm_clear,
        ):
            clear_predictions()
            st.success("All prediction history cleared.", icon=":material/check_circle:")
            st.rerun()

