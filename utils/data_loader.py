"""Shared cached loaders for dataset, trained model pipeline, and metadata."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "House Price Prediction Dataset.csv"
MODEL_PATH = BASE_DIR / "models" / "best_model.pkl"
METADATA_PATH = BASE_DIR / "models" / "model_metadata.json"


@st.cache_data(show_spinner="Loading dataset...")
def load_dataset() -> pd.DataFrame:
    """Load the original CSV dataset."""
    return pd.read_csv(DATA_PATH)


@st.cache_resource(show_spinner="Loading trained model pipeline...")
def load_model() -> Any:
    """Load the serialized scikit-learn preprocessing + model pipeline."""
    return joblib.load(MODEL_PATH)


@st.cache_data(show_spinner=False)
def load_metadata() -> dict[str, Any]:
    """Load model evaluation metrics, feature schema, and dataset stats."""
    return json.loads(METADATA_PATH.read_text(encoding="utf-8"))

