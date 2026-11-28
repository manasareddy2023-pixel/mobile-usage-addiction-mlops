from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent

PREPROCESSOR_CANDIDATES = [
    ROOT_DIR / "artifacts" / "preprocessor.pkl",
    ROOT_DIR / "artifacts" / "preprocessing.pkl",
]

MODEL_CANDIDATES = [
    ROOT_DIR / "artifacts" / "best_model.pkl",
    ROOT_DIR / "artifacts" / "models" / "random_forest.pkl",
    ROOT_DIR / "artifacts" / "models" / "gradient_boosting.pkl",
    ROOT_DIR / "artifacts" / "models" / "ridge.pkl",
]


def _load_preprocessor():
    for path in PREPROCESSOR_CANDIDATES:
        if path.exists():
            return joblib.load(path)
    return None


def _load_model():
    for path in MODEL_CANDIDATES:
        if path.exists():
            return joblib.load(path)
    return None


def test_model_artifact_loads():
    model = _load_model()
    assert model is not None, "Trained model artifact not found under artifacts/."
    assert hasattr(model, "predict"), "Loaded model does not have a predict() method."


def test_prediction_on_sample_input():
    model = _load_model()
    if model is None:
        pytest.skip("Trained model artifact not found.")

    preprocessor = _load_preprocessor()
    dataset_path = ROOT_DIR / "data" / "phone_addiction_dataset.csv"
    df_ref = pd.read_csv(dataset_path) if dataset_path.exists() else None

    daily_usage = 5.5
    sleep_hours = 6.5
    sample_row = {
        "Age": 18,
        "Gender": "Female",
        "Location": "Urban",
        "Daily_Usage_Hours": daily_usage,
        "Sleep_Hours": sleep_hours,
        "Screen_On_Time": 75.0,
        "Social_Media_Hours": 2.5,
        "Gaming_Hours": 1.0,
        "Work_Study_Hours": 3.0,
        "Intellectual_Performance": 5.0,
        "Usage_To_Sleep_Ratio": daily_usage / max(sleep_hours, 0.1),
    }

    if df_ref is not None:
        if "Location" in df_ref.columns and not df_ref["Location"].dropna().empty:
            sample_row["Location"] = str(df_ref["Location"].mode(dropna=True).iloc[0])
        if "Gender" in df_ref.columns and not df_ref["Gender"].dropna().empty:
            sample_row["Gender"] = str(df_ref["Gender"].mode(dropna=True).iloc[0])
        for col in df_ref.columns:
            if col not in sample_row:
                if pd.api.types.is_numeric_dtype(df_ref[col]):
                    sample_row[col] = float(df_ref[col].median()) if not df_ref[col].dropna().empty else 0.0
                else:
                    mode_vals = df_ref[col].mode(dropna=True)
                    sample_row[col] = str(mode_vals.iloc[0]) if not mode_vals.empty else ""

    X_df = pd.DataFrame([sample_row])
    X_ready = (
        preprocessor.transform(X_df)
        if preprocessor is not None
        else X_df.select_dtypes(include=[np.number]).fillna(0)
    )

    preds = model.predict(X_ready)
    assert len(preds) == 1
    pred_val = float(preds[0])
    assert np.isfinite(pred_val), f"Prediction is not finite: {pred_val}"