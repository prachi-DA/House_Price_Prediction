"""SQLite persistence layer for Prediction History."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DB_DIR = BASE_DIR / "data"
DB_PATH = DB_DIR / "prediction_history.db"


def _get_connection() -> sqlite3.Connection:
    DB_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            model_name TEXT NOT NULL,
            predicted_price REAL NOT NULL,
            features_json TEXT NOT NULL
        )
        """
    )
    conn.commit()
    return conn


def save_prediction(
    features: dict[str, Any], predicted_price: float, model_name: str
) -> int:
    """Insert a new prediction record into SQLite and return its row ID."""
    conn = _get_connection()
    try:
        cur = conn.execute(
            """
            INSERT INTO predictions (created_at, model_name, predicted_price, features_json)
            VALUES (?, ?, ?, ?)
            """,
            (
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                model_name,
                float(predicted_price),
                json.dumps(features),
            ),
        )
        conn.commit()
        return int(cur.lastrowid)
    finally:
        conn.close()


def fetch_predictions() -> pd.DataFrame:
    """Return all saved predictions ordered newest-first as a flattened DataFrame."""
    conn = _get_connection()
    try:
        rows = conn.execute(
            "SELECT id, created_at, model_name, predicted_price, features_json "
            "FROM predictions ORDER BY id DESC"
        ).fetchall()
    finally:
        conn.close()

    if not rows:
        return pd.DataFrame()

    records: list[dict[str, Any]] = []
    for row_id, created_at, model_name, pred_price, feat_json in rows:
        feats = json.loads(feat_json)
        records.append(
            {
                "ID": row_id,
                "Timestamp": created_at,
                "Predicted Price ($)": round(float(pred_price), 2),
                "Model": model_name,
                **feats,
            }
        )
    return pd.DataFrame(records)


def delete_prediction(record_id: int) -> None:
    """Delete a single prediction record by ID."""
    conn = _get_connection()
    try:
        conn.execute("DELETE FROM predictions WHERE id = ?", (int(record_id),))
        conn.commit()
    finally:
        conn.close()


def clear_predictions() -> None:
    """Remove all prediction history records."""
    conn = _get_connection()
    try:
        conn.execute("DELETE FROM predictions")
        conn.commit()
    finally:
        conn.close()

