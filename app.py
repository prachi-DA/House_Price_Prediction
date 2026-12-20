"""House Price Prediction System — Streamlit Web Application Entrypoint."""

from __future__ import annotations

import streamlit as st

st.set_page_config(
    page_title="House Price Prediction System",
    page_icon=":material/home_work:",
    layout="wide",
)

pages = [
    st.Page(
        "app_pages/home.py",
        title="Home dashboard",
        icon=":material/dashboard:",
        help=(
            "Executive overview of dataset KPIs, price distributions, "
            "correlation heatmap, and model insights."
        ),
    ),
    st.Page(
        "app_pages/prediction.py",
        title="House price prediction",
        icon=":material/real_estate_agent:",
        help=(
            "Predict property prices using the trained ML pipeline, view "
            "approximate price ranges, and export PDF/CSV reports."
        ),
    ),
    st.Page(
        "app_pages/comparison.py",
        title="Property comparison",
        icon=":material/compare_arrows:",
        help=(
            "Compare 2 or 3 property configurations side-by-side with "
            "predicted prices and feature differences."
        ),
    ),
    st.Page(
        "app_pages/history.py",
        title="Prediction history",
        icon=":material/history:",
        help=(
            "Search, filter, manage, and export past property price "
            "predictions stored in SQLite."
        ),
    ),
    st.Page(
        "app_pages/data_analysis.py",
        title="Data analytics",
        icon=":material/analytics:",
        help=(
            "Interactive exploratory data analysis with filters, data quality "
            "audits, correlations, and downloadable reports."
        ),
    ),
    st.Page(
        "app_pages/explainable_ai.py",
        title="Explainable AI",
        icon=":material/psychology:",
        help=(
            "Inspect global feature importance, top 5 price drivers, and "
            "positive/negative per-prediction contributions."
        ),
    ),
    st.Page(
        "app_pages/model_performance.py",
        title="Model performance",
        icon=":material/model_training:",
        help=(
            "Compare 5 regression algorithms on MAE, MSE, RMSE, R2, "
            "residuals, and prediction error analysis."
        ),
    ),
    st.Page(
        "app_pages/about.py",
        title="About project",
        icon=":material/info:",
        help=(
            "Project introduction, problem statement, objectives, tech stack, "
            "ML workflow, and conclusions."
        ),
    ),
]

page = st.navigation(pages, position="sidebar")

with st.sidebar:
    st.caption("Real Estate ML Analytics Platform")

st.title(page.title, icon=page.icon, anchor=False)
page.run()
