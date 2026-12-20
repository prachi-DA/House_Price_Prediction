# House Price Prediction System Using Machine Learning

An advanced, end-to-end **Real Estate Valuation & Predictive Analytics Platform** built with **Python**, **Scikit-learn**, **Apache ECharts**, **SQLite**, **ReportLab**, and **Streamlit**.

---

## Key Features (8-Page Platform)

1. **Home Dashboard:** Executive KPIs (total properties, average/min/max house prices, feature count, best ML model, R² score, data quality), price distribution, category comparison, correlation heatmap, and dataset insights.
2. **House Price Prediction:** Logical property input form with sliders/dropdowns, validation, Reset Form, live valuation card with approximate price range (±1 Test MAE), top prediction drivers, SQLite auto-logging, and downloadable **PDF** & **CSV** reports.
3. **Property Comparison:** Compare 2 or 3 property configurations side-by-side with model-based valuations, price deltas, comparison chart, and feature difference table.
4. **Prediction History:** Persistent SQLite log (`data/prediction_history.db`) with search, location/price filtering, individual delete, clear-all with confirmation, and CSV export.
5. **Data Analytics:** Interactive dataset filters, preview, descriptive statistics, missing/duplicate/outlier audits, correlation heatmap, feature distributions, and downloadable **Dataset Analysis PDF** & filtered CSV.
6. **Explainable AI (XAI):** Global feature importance, Top 5 price drivers, signed standardized coefficients, and per-property positive/negative contribution breakdown.
7. **Model Performance:** Reproducible 5-model benchmark (MAE, MSE, RMSE, R², 5-Fold CV R²), Actual vs. Predicted scatter plot, residual distribution, and prediction error analysis.
8. **About Project:** Problem statement, objectives, tech stack, ML workflow diagram, and conclusions.

---

## Dataset & Model Results

- **Dataset:** `House Price Prediction Dataset.csv` (2,000 rows, 10 columns, 0 missing values, 0 duplicates)
- **Target:** `Price` (Min: \$50,005 | Mean: \$537,676.86 | Max: \$999,656)
- **Train/Test Split:** 80% train (1,600 rows) / 20% test (400 rows), split prior to preprocessing to prevent data leakage.

| Algorithm | MAE (\$) | RMSE (\$) | R² Score | 5-Fold CV R² |
| --- | ---: | ---: | ---: | ---: |
| **Ridge Regression (Best)** | **243,254.15** | **279,853.66** | **-0.0067** | **-0.0108** |
| Linear Regression | 243,241.98 | 279,859.73 | -0.0067 | -0.0110 |
| Gradient Boosting Regressor | 247,385.92 | 288,306.82 | -0.0684 | -0.0442 |
| Random Forest Regressor | 250,199.80 | 288,755.93 | -0.0717 | -0.0563 |
| Decision Tree Regressor | 260,152.92 | 305,183.22 | -0.1971 | -0.1560 |

---

## Project Structure

```text
House_Price_Prediction/
├── .streamlit/
│   └── config.toml
├── app.py
├── app_pages/
│   ├── home.py
│   ├── prediction.py
│   ├── comparison.py
│   ├── history.py
│   ├── data_analysis.py
│   ├── explainable_ai.py
│   ├── model_performance.py
│   └── about.py
├── utils/
│   ├── __init__.py
│   ├── charts.py
│   ├── data_loader.py
│   ├── history_db.py
│   ├── ml_utils.py
│   └── report_generator.py
├── train_model.py
├── generate_report.py
├── requirements.txt
├── README.md
├── House Price Prediction Dataset.csv
├── models/
│   ├── best_model.pkl
│   └── model_metadata.json
├── reports/
│   └── Project_Report.pdf
└── screenshots/
    ├── home_dashboard.png
    ├── prediction_page.png
    ├── property_comparison.png
    ├── prediction_history.png
    ├── data_analysis.png
    ├── explainable_ai.png
    └── model_performance.png
```

---

## Installation & Running Locally

```bash
pip install -r requirements.txt
python train_model.py
streamlit run app.py
```

---

## Screenshots

### Home Dashboard
![Home Dashboard](screenshots/home_dashboard.png)

### House Price Prediction
![House Price Prediction](screenshots/prediction_page.png)

### Property Comparison
![Property Comparison](screenshots/property_comparison.png)

### Explainable AI
![Explainable AI](screenshots/explainable_ai.png)
