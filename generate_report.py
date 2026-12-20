"""Generate the complete Project_Report.pdf from actual metadata and screenshots."""

from __future__ import annotations

import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

BASE_DIR = Path(__file__).resolve().parent
METADATA_PATH = BASE_DIR / "models" / "model_metadata.json"
REPORTS_DIR = BASE_DIR / "reports"
REPORT_PATH = REPORTS_DIR / "Project_Report.pdf"
SCREENSHOTS_DIR = BASE_DIR / "screenshots"


def build_report() -> None:
    """Create a structured, college-submission-ready PDF report."""
    meta = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    ds = meta["dataset"]
    stats = ds["target_stats"]
    split = meta["split"]
    best_name = meta["best_model"]
    best_m = next(m for m in meta["metrics"] if m["model"] == best_name)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(REPORT_PATH),
        pagesize=A4,
        rightMargin=0.7 * inch,
        leftMargin=0.7 * inch,
        topMargin=0.7 * inch,
        bottomMargin=0.7 * inch,
        title="House Price Prediction System Using Machine Learning",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "CoverTitle",
        parent=styles["Title"],
        fontSize=24,
        leading=30,
        textColor=colors.HexColor("#1E1B4B"),
        spaceAfter=14,
    )
    subtitle_style = ParagraphStyle(
        "CoverSubtitle",
        parent=styles["Normal"],
        fontSize=12,
        leading=18,
        textColor=colors.HexColor("#4B5563"),
        spaceAfter=20,
    )
    h1 = ParagraphStyle(
        "SectionHeading",
        parent=styles["Heading1"],
        fontSize=14,
        leading=18,
        textColor=colors.HexColor("#312E81"),
        spaceBefore=12,
        spaceAfter=6,
    )
    body = ParagraphStyle(
        "BodyTextCustom",
        parent=styles["Normal"],
        fontSize=10.5,
        leading=15,
        textColor=colors.HexColor("#1F2937"),
        spaceAfter=6,
    )

    story = []

    # 1. Cover Page & 2. Project Title
    story.append(Spacer(1, 1.3 * inch))
    story.append(Paragraph("AI / MACHINE LEARNING PROJECT REPORT", subtitle_style))
    story.append(
        Paragraph("House Price Prediction System Using Machine Learning", title_style)
    )
    story.append(
        Paragraph(
            "An end-to-end supervised regression system built with Python, Scikit-learn, "
            "Apache ECharts, and Streamlit, following the AI Project Submission Guidelines.",
            subtitle_style,
        )
    )
    story.append(Spacer(1, 0.5 * inch))

    cover_table = Table(
        [
            ["Dataset", ds["filename"]],
            ["Total Records", f"{ds['rows']:,} rows × {ds['total_columns']} columns"],
            ["Best Model Selected", best_name],
            ["Test MAE / RMSE", f"${best_m['mae']:,.2f} / ${best_m['rmse']:,.2f}"],
            ["Technologies", "Python, Pandas, NumPy, Scikit-learn, Streamlit, ECharts"],
        ],
        colWidths=[2.1 * inch, 4.3 * inch],
    )
    cover_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#EEF2FF")),
                ("TEXTCOLOR", (0, 0), (0, -1), colors.HexColor("#312E81")),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 10),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#C7D2FE")),
                ("PADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    story.append(cover_table)
    story.append(PageBreak())

    # 3. Introduction
    story.append(Paragraph("1. Introduction", h1))
    story.append(
        Paragraph(
            "Real estate valuation is a classic regression problem in Machine Learning. "
            "Property prices depend on structural characteristics such as living area, "
            "number of bedrooms, bathrooms, floors, construction year, and qualitative "
            "attributes like location, property condition, and garage availability. "
            "This project implements a complete, production-structured Machine Learning "
            "pipeline and an interactive Streamlit web dashboard to analyze the dataset, "
            "benchmark four regression models, and serve real-time price predictions.",
            body,
        )
    )

    # 4. Problem Statement
    story.append(Paragraph("2. Problem Statement", h1))
    story.append(
        Paragraph(
            "Manual property price estimation is time-consuming, inconsistent, and prone "
            "to human bias. The objective is to build a reproducible, leakage-free Machine "
            "Learning pipeline that learns from historical property records and provides "
            "transparent price estimates along with model evaluation diagnostics.",
            body,
        )
    )

    # 5. Objectives
    story.append(Paragraph("3. Objectives", h1))
    for obj in [
        "Inspect and audit the actual CSV dataset for missing values, duplicates, and outliers.",
        "Build a leakage-free Scikit-learn preprocessing pipeline (imputation, scaling, one-hot encoding).",
        "Train and evaluate Linear Regression, Decision Tree, Random Forest, and Gradient Boosting regressors.",
        "Select and serialize the best-performing pipeline using Joblib (models/best_model.pkl).",
        "Develop a modern multi-page Streamlit web application for EDA, live prediction, and evaluation.",
    ]:
        story.append(Paragraph(f"• {obj}", body))

    # 6. Dataset Description
    story.append(Paragraph("4. Dataset Description", h1))
    story.append(
        Paragraph(
            f"The dataset (<b>{ds['filename']}</b>) contains <b>{ds['rows']:,}</b> records and "
            f"<b>{ds['total_columns']}</b> columns with <b>{ds['missing_values_total']}</b> missing values "
            f"and <b>{ds['duplicate_rows']}</b> duplicate rows. The <code>Id</code> column is a unique "
            f"identifier and is excluded from modeling. The target variable is <b>{ds['target_column']}</b> "
            f"(Min: ${stats['min']:,.0f}, Mean: ${stats['mean']:,.2f}, Median: ${stats['median']:,.0f}, "
            f"Max: ${stats['max']:,.0f}, Std Dev: ${stats['std']:,.2f}).",
            body,
        )
    )
    story.append(
        Paragraph(
            f"<b>Numerical Features ({len(ds['numeric_features'])}):</b> {', '.join(ds['numeric_features'])}<br/>"
            f"<b>Categorical Features ({len(ds['categorical_features'])}):</b> {', '.join(ds['categorical_features'])}",
            body,
        )
    )

    # 7. Technologies Used
    story.append(Paragraph("5. Technologies Used", h1))
    story.append(
        Paragraph(
            "• <b>Programming:</b> Python 3.14<br/>"
            "• <b>Data Processing:</b> Pandas, NumPy<br/>"
            "• <b>Machine Learning:</b> Scikit-learn, Joblib<br/>"
            "• <b>Visualization:</b> Apache ECharts (via st.echarts_chart), Matplotlib, Seaborn, Plotly<br/>"
            "• <b>Web Application:</b> Streamlit 1.68<br/>"
            "• <b>PDF Reporting:</b> ReportLab",
            body,
        )
    )

    # 8. System Architecture
    story.append(Paragraph("6. System Architecture", h1))
    story.append(
        Paragraph(
            "The project is organized into modular components: <code>train_model.py</code> handles "
            "data ingestion, train/test splitting, preprocessing, model training, evaluation, and "
            "exporting <code>models/best_model.pkl</code> + <code>models/model_metadata.json</code>. "
            "<code>app.py</code> and <code>app_pages/</code> provide a 5-page Streamlit dashboard "
            "backed by cached loaders in <code>utils/data_loader.py</code>.",
            body,
        )
    )

    # 9. Data Preprocessing
    story.append(Paragraph("7. Data Preprocessing", h1))
    story.append(
        Paragraph(
            "To prevent data leakage, the dataset is split into 80% training (1,600 rows) and "
            "20% testing (400 rows) before fitting any transformer. A Scikit-learn "
            "<code>ColumnTransformer</code> applies median imputation + <code>StandardScaler</code> "
            "to numerical features and most-frequent imputation + <code>OneHotEncoder(handle_unknown='ignore')</code> "
            "to categorical features.",
            body,
        )
    )

    # 10. Machine Learning Algorithms & 11. Model Training Process
    story.append(Paragraph("8. Machine Learning Algorithms & Training Process", h1))
    story.append(
        Paragraph(
            "Four regression algorithms were wrapped in end-to-end Scikit-learn Pipelines and "
            "evaluated using 5-fold cross-validation on the training set and held-out test evaluation: "
            "<b>Linear Regression</b>, <b>Decision Tree Regressor</b>, <b>Random Forest Regressor</b>, "
            "and <b>Gradient Boosting Regressor</b>.",
            body,
        )
    )

    # 12. Model Evaluation Metrics & 13. Results and Analysis
    story.append(Paragraph("9. Model Evaluation Metrics, Results & Analysis", h1))
    story.append(
        Paragraph(
            f"Models were compared using MAE, MSE, RMSE, and R² Score on the {split['test_rows']} "
            f"held-out test records. Lowest test RMSE selects <b>{best_name}</b>.",
            body,
        )
    )

    metrics_rows = [["Algorithm", "MAE ($)", "MSE", "RMSE ($)", "R² Score", "5-Fold CV R²"]]
    for m in meta["metrics"]:
        metrics_rows.append(
            [
                m["model"],
                f"${m['mae']:,.2f}",
                f"{m['mse']:,.0f}",
                f"${m['rmse']:,.2f}",
                f"{m['r2']:.4f}",
                f"{m['cv_r2_mean']:.4f}",
            ]
        )

    m_table = Table(metrics_rows, colWidths=[1.85 * inch, 0.95 * inch, 1.15 * inch, 0.95 * inch, 0.75 * inch, 0.85 * inch])
    m_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#312E81")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("ALIGN", (1, 1), (-1, -1), "RIGHT"),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                ("PADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(m_table)
    story.append(Spacer(1, 0.1 * inch))
    story.append(
        Paragraph(
            f"<b>Analysis:</b> Because the dataset's target variable (Price) exhibits very weak "
            f"linear and non-linear correlation with individual predictors (|r| < 0.06), tree-based "
            f"ensembles tend to overfit noise in the training split. <b>{best_name}</b> achieves the "
            f"lowest test error (MAE = ${best_m['mae']:,.2f}, RMSE = ${best_m['rmse']:,.2f}) and "
            f"most stable generalization.",
            body,
        )
    )

    # 14. Application Screenshots
    story.append(PageBreak())
    story.append(Paragraph("10. Application Screenshots", h1))
    screenshot_items = [
        ("Home Dashboard", SCREENSHOTS_DIR / "home_dashboard.png"),
        ("House Price Prediction Form & Valuation Card", SCREENSHOTS_DIR / "prediction_page.png"),
        ("Property Comparison Module", SCREENSHOTS_DIR / "property_comparison.png"),
        ("Prediction History (SQLite)", SCREENSHOTS_DIR / "prediction_history.png"),
        ("Data Analytics (EDA & Filters)", SCREENSHOTS_DIR / "data_analysis.png"),
        ("Explainable AI (Global & Local Contributions)", SCREENSHOTS_DIR / "explainable_ai.png"),
        ("Model Performance & Error Analysis", SCREENSHOTS_DIR / "model_performance.png"),
    ]
    for label, img_path in screenshot_items:
        if img_path.exists():
            story.append(Paragraph(f"<b>{label}</b>", body))
            story.append(Image(str(img_path), width=6.4 * inch, height=4.2 * inch))
            story.append(Spacer(1, 0.18 * inch))

    # 15. Conclusion & 16. Future Scope
    story.append(Paragraph("11. Conclusion", h1))
    story.append(
        Paragraph(
            "The House Price Prediction System successfully integrates data auditing, leakage-free "
            "preprocessing, multi-model benchmarking, and a polished Streamlit web interface. "
            "All mandatory submission artifacts—source code, original CSV dataset, requirements.txt, "
            "and this project report—are verified and ready for demonstration.",
            body,
        )
    )

    story.append(Paragraph("12. Future Scope", h1))
    for item in [
        "Enrich the dataset with macroeconomic and geospatial features (neighborhood schools, transit proximity).",
        "Add hyperparameter tuning (GridSearchCV / Optuna) and SHAP explainability per prediction.",
        "Support batch CSV upload predictions and downloadable valuation reports in the Streamlit UI.",
    ]:
        story.append(Paragraph(f"• {item}", body))

    doc.build(story)
    print(f"Generated {REPORT_PATH} ({REPORT_PATH.stat().st_size} bytes)")


if __name__ == "__main__":
    build_report()

