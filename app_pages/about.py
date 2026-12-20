"""About Project page."""

from __future__ import annotations

import streamlit as st

from utils.data_loader import load_metadata

meta = load_metadata()
ds_info = meta["dataset"]
best_name = meta["best_model"]
best_metrics = next(m for m in meta["metrics"] if m["model"] == best_name)

with st.container(border=True):
    st.subheader("Project introduction")
    st.markdown(
        "The **House Price Prediction System** is an end-to-end Machine Learning web "
        "application designed to analyze residential property data, train and benchmark "
        "multiple regression algorithms, and provide an interactive interface for "
        "estimating house prices."
    )

col1, col2 = st.columns(2, gap="medium")

with col1:
    with st.container(border=True):
        st.subheader("Problem statement")
        st.markdown(
            "Accurately estimating residential property prices is challenging because "
            "valuations depend on a combination of structural attributes (area, bedrooms, "
            "bathrooms, floors, year built) and categorical characteristics (location, "
            "condition, garage availability). Manual estimation is subjective and slow, "
            "requiring a reproducible, data-driven ML pipeline."
        )

with col2:
    with st.container(border=True):
        st.subheader("Project objectives")
        st.markdown(
            "- Perform comprehensive exploratory data analysis on the 2,000-record dataset.\n"
            "- Build a leakage-free preprocessing pipeline using `ColumnTransformer`.\n"
            "- Train and compare Linear Regression, Decision Tree, Random Forest, and Gradient Boosting.\n"
            "- Deploy the best-performing model (`best_model.pkl`) in an interactive Streamlit dashboard."
        )

col3, col4 = st.columns(2, gap="medium")

with col3:
    with st.container(border=True):
        st.subheader("Technologies used")
        st.markdown(
            "- **Programming Language:** Python 3.14\n"
            "- **Data Processing:** Pandas, NumPy\n"
            "- **Machine Learning:** Scikit-learn, Joblib\n"
            "- **Visualization:** Apache ECharts (`st.echarts_chart`), Matplotlib, Seaborn, Plotly\n"
            "- **Web Framework:** Streamlit\n"
            "- **Reporting:** ReportLab (PDF generation)"
        )

with col4:
    with st.container(border=True):
        st.subheader("Machine Learning workflow")
        st.mermaid_chart(
            """
            flowchart LR
                A[CSV Dataset] --> B[Train/Test Split 80/20]
                B --> C[ColumnTransformer]
                C --> D[Train 4 Regressors]
                D --> E[Evaluate MAE / RMSE / R2]
                E --> F[Save best_model.pkl]
                F --> G[Streamlit Dashboard]
            """,
            alt="End-to-end machine learning workflow from CSV dataset to Streamlit dashboard",
        )

with st.container(border=True):
    st.subheader("Conclusion")
    st.markdown(
        f"Across {ds_info['rows']:,} property records and {len(ds_info['feature_columns'])} "
        f"predictive features, **{best_name}** achieved the strongest generalization on the "
        f"held-out test set with **MAE = ${best_metrics['mae']:,.2f}** and "
        f"**RMSE = ${best_metrics['rmse']:,.2f}**. Because the underlying dataset has weak "
        "linear and non-linear feature-target correlations, simpler linear modeling "
        "avoided overfitting better than deeper tree ensembles."
    )

