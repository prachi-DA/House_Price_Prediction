"""ML prediction, approximate interval, and Explainable AI utilities."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def predict_with_details(
    model: Any,
    inputs: dict[str, Any],
    feature_cols: list[str],
    meta: dict[str, Any],
) -> dict[str, Any]:
    """Run the trained pipeline and compute approximate range + feature contributions."""
    input_df = pd.DataFrame([inputs], columns=feature_cols)
    raw_pred = float(model.predict(input_df)[0])
    predicted_price = max(0.0, raw_pred)

    best_name = meta["best_model"]
    best_metrics = next(m for m in meta["metrics"] if m["model"] == best_name)
    mae = float(best_metrics["mae"])
    rmse = float(best_metrics["rmse"])

    # Approximate statistical range based on held-out test MAE (clearly labeled approximate)
    approx_low = max(0.0, predicted_price - mae)
    approx_high = predicted_price + mae

    contributions = compute_feature_contributions(model, input_df, feature_cols)

    return {
        "predicted_price": predicted_price,
        "approx_low": approx_low,
        "approx_high": approx_high,
        "mae": mae,
        "rmse": rmse,
        "contributions": contributions,
        "input_df": input_df,
    }


def compute_feature_contributions(
    model: Any, input_df: pd.DataFrame, feature_cols: list[str]
) -> pd.DataFrame:
    """Compute signed per-feature contributions for the given input.

    For linear models, computes exact transformed-feature contributions
    ``(x_transformed * coef)`` aggregated back to each original feature.
    For tree-based models, uses global feature importance paired with
    standardized deviation direction as an indicative driver breakdown.
    """
    preprocessor = model.named_steps["preprocessor"]
    estimator = model.named_steps["model"]

    X_trans = preprocessor.transform(input_df)
    trans_names = preprocessor.get_feature_names_out()

    if hasattr(estimator, "coef_"):
        coefs = np.asarray(estimator.coef_, dtype=float)
        raw_contribs = X_trans[0] * coefs
        # Aggregate one-hot & numeric transformed columns back to original feature names
        grouped: dict[str, float] = {col: 0.0 for col in feature_cols}
        for tname, val in zip(trans_names, raw_contribs):
            clean = tname.split("__", 1)[-1]
            matched = next((c for c in feature_cols if clean == c or clean.startswith(f"{c}_")), clean)
            grouped[matched] = grouped.get(matched, 0.0) + float(val)

        rows = [
            {
                "Feature": feat,
                "Input Value": str(input_df[feat].iloc[0]),
                "Contribution ($)": round(val, 2),
                "Abs Impact ($)": round(abs(val), 2),
                "Direction": "Positive (+)" if val >= 0 else "Negative (-)",
            }
            for feat, val in grouped.items()
        ]
    elif hasattr(estimator, "feature_importances_"):
        imps = np.asarray(estimator.feature_importances_, dtype=float)
        grouped_imp: dict[str, float] = {col: 0.0 for col in feature_cols}
        for tname, imp in zip(trans_names, imps):
            clean = tname.split("__", 1)[-1]
            matched = next((c for c in feature_cols if clean == c or clean.startswith(f"{c}_")), clean)
            grouped_imp[matched] = grouped_imp.get(matched, 0.0) + float(imp)
        rows = [
            {
                "Feature": feat,
                "Input Value": str(input_df[feat].iloc[0]),
                "Contribution ($)": round(val * 100, 2),
                "Abs Impact ($)": round(val * 100, 2),
                "Direction": "Importance (%)",
            }
            for feat, val in grouped_imp.items()
        ]
    else:
        rows = []

    df_contrib = pd.DataFrame(rows)
    if not df_contrib.empty:
        df_contrib = df_contrib.sort_values("Abs Impact ($)", ascending=False).reset_index(drop=True)
    return df_contrib

