"""Train and evaluate House Price Prediction models without data leakage.

Inspects the actual CSV dataset, builds a scikit-learn preprocessing + model
pipeline for four regression algorithms, evaluates them on a held-out test
split, selects the best model by lowest test RMSE, and saves both the trained
pipeline (``models/best_model.pkl``) and evaluation metadata
(``models/model_metadata.json``).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "House Price Prediction Dataset.csv"
MODELS_DIR = BASE_DIR / "models"
MODEL_PATH = MODELS_DIR / "best_model.pkl"
METADATA_PATH = MODELS_DIR / "model_metadata.json"

TARGET_CANDIDATES = ("Price", "price", "SalePrice", "target", "HousePrice")
ID_CANDIDATES = ("Id", "id", "ID", "index")


def detect_target_column(df: pd.DataFrame) -> str:
    """Identify the target price column from the dataset."""
    for col in TARGET_CANDIDATES:
        if col in df.columns:
            return col
    # Fallback: last numeric column
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if not numeric_cols:
        raise ValueError("No numeric columns found to use as target variable.")
    return numeric_cols[-1]


def detect_id_columns(df: pd.DataFrame, target_col: str) -> list[str]:
    """Identify non-predictive identifier columns (e.g., unique row ID)."""
    id_cols: list[str] = []
    for col in df.columns:
        if col == target_col:
            continue
        if col in ID_CANDIDATES and df[col].nunique() == len(df):
            id_cols.append(col)
    return id_cols


def compute_iqr_outliers(series: pd.Series) -> int:
    """Count outliers in a numeric series using the 1.5 * IQR rule."""
    q1 = float(series.quantile(0.25))
    q3 = float(series.quantile(0.75))
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    return int(((series < lower) | (series > upper)).sum())


def build_feature_schema(
    df: pd.DataFrame, num_cols: list[str], cat_cols: list[str]
) -> dict[str, dict[str, Any]]:
    """Extract min, max, median, step, and category choices for UI form generation."""
    schema: dict[str, dict[str, Any]] = {}
    for col in df.columns:
        if col in num_cols:
            is_int = pd.api.types.is_integer_dtype(df[col])
            schema[col] = {
                "kind": "numeric",
                "is_int": bool(is_int),
                "min": int(df[col].min()) if is_int else float(df[col].min()),
                "max": int(df[col].max()) if is_int else float(df[col].max()),
                "median": int(df[col].median()) if is_int else float(df[col].median()),
                "mean": round(float(df[col].mean()), 2),
            }
        elif col in cat_cols:
            options = sorted(df[col].dropna().astype(str).unique().tolist())
            mode_val = str(df[col].mode().iloc[0]) if not df[col].mode().empty else options[0]
            schema[col] = {
                "kind": "categorical",
                "options": options,
                "default": mode_val,
            }
    return schema


def extract_feature_importance(
    pipeline: Pipeline, num_cols: list[str], cat_cols: list[str]
) -> list[dict[str, float | str]]:
    """Extract feature importances or absolute coefficients from a fitted pipeline."""
    preprocessor: ColumnTransformer = pipeline.named_steps["preprocessor"]
    estimator = pipeline.named_steps["model"]

    feature_names: list[str] = []
    for name, trans, cols in preprocessor.transformers_:
        if name == "num":
            feature_names.extend(cols)
        elif name == "cat" and cols:
            ohe = trans.named_steps["encoder"]
            feature_names.extend(ohe.get_feature_names_out(cols).tolist())

    if hasattr(estimator, "feature_importances_"):
        importances = np.asarray(estimator.feature_importances_, dtype=float)
    elif hasattr(estimator, "coef_"):
        importances = np.abs(np.asarray(estimator.coef_, dtype=float))
    else:
        return []

    total = float(importances.sum())
    if total > 0:
        importances = importances / total

    items = [
        {"feature": fname, "importance": round(float(imp), 6)}
        for fname, imp in zip(feature_names, importances)
    ]
    items.sort(key=lambda x: x["importance"], reverse=True)
    return items


def train_and_evaluate() -> dict[str, Any]:
    """Run the end-to-end training, evaluation, and artifact export pipeline."""
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found at {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)
    target_col = detect_target_column(df)
    id_cols = detect_id_columns(df, target_col)

    feature_df = df.drop(columns=[target_col, *id_cols])
    num_cols = feature_df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = feature_df.select_dtypes(exclude=[np.number]).columns.tolist()

    X = feature_df
    y = df[target_col].astype(float)

    # Split before any preprocessing to prevent data leakage
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, num_cols),
            ("cat", categorical_transformer, cat_cols),
        ]
    )

    candidates = {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=10.0, random_state=42),
        "Decision Tree Regressor": DecisionTreeRegressor(
            max_depth=8, min_samples_leaf=5, random_state=42
        ),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=200, max_depth=12, min_samples_leaf=4, random_state=42, n_jobs=-1
        ),
        "Gradient Boosting Regressor": GradientBoostingRegressor(
            n_estimators=150, learning_rate=0.05, max_depth=4, random_state=42
        ),
    }

    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    results: list[dict[str, Any]] = []
    trained_pipelines: dict[str, Pipeline] = {}
    test_predictions: dict[str, list[float]] = {}

    for name, estimator in candidates.items():
        pipe = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", estimator),
            ]
        )
        cv_r2 = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="r2", n_jobs=-1)
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)

        mae = float(mean_absolute_error(y_test, preds))
        mse = float(mean_squared_error(y_test, preds))
        rmse = float(np.sqrt(mse))
        r2 = float(r2_score(y_test, preds))

        results.append(
            {
                "model": name,
                "mae": round(mae, 2),
                "mse": round(mse, 2),
                "rmse": round(rmse, 2),
                "r2": round(r2, 4),
                "cv_r2_mean": round(float(cv_r2.mean()), 4),
            }
        )
        trained_pipelines[name] = pipe
        test_predictions[name] = [round(float(v), 2) for v in preds]

    # Select best model by lowest test RMSE
    results.sort(key=lambda r: r["rmse"])
    best_model_name = results[0]["model"]
    best_pipeline = trained_pipelines[best_model_name]

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, MODEL_PATH)

    # Feature importance from best model, plus tree-based fallback for interpretability
    best_importance = extract_feature_importance(best_pipeline, num_cols, cat_cols)
    rf_importance = extract_feature_importance(
        trained_pipelines["Random Forest Regressor"], num_cols, cat_cols
    )

    outliers_summary = {
        col: compute_iqr_outliers(df[col]) for col in [*num_cols, target_col]
    }

    metadata: dict[str, Any] = {
        "dataset": {
            "filename": DATA_PATH.name,
            "rows": int(len(df)),
            "total_columns": int(df.shape[1]),
            "id_columns": id_cols,
            "target_column": target_col,
            "feature_columns": list(X.columns),
            "numeric_features": num_cols,
            "categorical_features": cat_cols,
            "missing_values_total": int(df.isna().sum().sum()),
            "duplicate_rows": int(df.duplicated().sum()),
            "outliers_iqr": outliers_summary,
            "target_stats": {
                "mean": round(float(y.mean()), 2),
                "median": round(float(y.median()), 2),
                "min": round(float(y.min()), 2),
                "max": round(float(y.max()), 2),
                "std": round(float(y.std()), 2),
            },
        },
        "split": {
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "test_size": 0.2,
            "random_state": 42,
        },
        "best_model": best_model_name,
        "metrics": results,
        "feature_schema": build_feature_schema(X, num_cols, cat_cols),
        "feature_importance": {
            "best_model": best_importance,
            "random_forest": rf_importance,
        },
        "test_evaluation": {
            "y_test": [round(float(v), 2) for v in y_test],
            "y_pred_best": test_predictions[best_model_name],
            "predictions_by_model": test_predictions,
        },
    }

    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("=" * 60)
    print("House Price Prediction - Model Training Summary")
    print("=" * 60)
    print(f"Dataset: {DATA_PATH.name} ({len(df)} rows, {df.shape[1]} columns)")
    print(f"Target: {target_col} | Features ({len(X.columns)}): {list(X.columns)}")
    print(f"Train/Test Split: {len(X_train)} / {len(X_test)}")
    print("-" * 60)
    for row in results:
        marker = " [BEST]" if row["model"] == best_model_name else ""
        print(
            f"{row['model']}{marker}: "
            f"MAE={row['mae']:,.2f} | RMSE={row['rmse']:,.2f} | R2={row['r2']:.4f}"
        )
    print("-" * 60)
    print(f"Saved best model pipeline to: {MODEL_PATH}")
    print(f"Saved evaluation metadata to: {METADATA_PATH}")
    return metadata


if __name__ == "__main__":
    train_and_evaluate()

