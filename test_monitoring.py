from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent

REPORT_CANDIDATES = [
    ROOT_DIR / "reports" / "evaluation_report.json",
    ROOT_DIR / "reports" / "metrics.json",
    ROOT_DIR / "artifacts" / "evaluation_report.json",
]


def test_evaluation_report_valid():
    report_path = next((p for p in REPORT_CANDIDATES if p.exists()), None)
    if report_path is None:
        pytest.skip("Evaluation report JSON not found.")

    with open(report_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    assert isinstance(data, dict) and len(data) > 0, "Evaluation report JSON is empty."


def test_prediction_drift_sensitivity():
    model_path = ROOT_DIR / "artifacts" / "best_model.pkl"
    if not model_path.exists():
        pytest.skip("artifacts/best_model.pkl not found.")

    model = joblib.load(model_path)
    prep_path = ROOT_DIR / "artifacts" / "preprocessor.pkl"
    preprocessor = joblib.load(prep_path) if prep_path.exists() else None
    dataset_path = ROOT_DIR / "data" / "phone_addiction_dataset.csv"
    df_ref = pd.read_csv(dataset_path) if dataset_path.exists() else None

    def _make_row(usage: float, sleep: float) -> pd.DataFrame:
        row = {
            "Age": 20,
            "Gender": "Male",
            "Location": "Urban",
            "Daily_Usage_Hours": usage,
            "Sleep_Hours": sleep,
            "Screen_On_Time": usage * 15.0,
            "Social_Media_Hours": usage * 0.5,
            "Gaming_Hours": usage * 0.25,
            "Work_Study_Hours": 3.0,
            "Intellectual_Performance": 6.0,
            "Usage_To_Sleep_Ratio": usage / max(sleep, 0.1),
        }
        if df_ref is not None:
            for col in df_ref.columns:
                if col not in row:
                    if pd.api.types.is_numeric_dtype(df_ref[col]):
                        row[col] = float(df_ref[col].median()) if not df_ref[col].dropna().empty else 0.0
                    else:
                        mode_vals = df_ref[col].mode(dropna=True)
                        row[col] = str(mode_vals.iloc[0]) if not mode_vals.empty else ""
        df_row = pd.DataFrame([row])
        return (
            preprocessor.transform(df_row)
            if preprocessor is not None
            else df_row.select_dtypes(include=[np.number]).fillna(0)
        )

    low_usage_pred = float(model.predict(_make_row(usage=1.5, sleep=8.0))[0])
    high_usage_pred = float(model.predict(_make_row(usage=10.0, sleep=4.5))[0])

    assert np.isfinite(low_usage_pred) and np.isfinite(high_usage_pred)
    assert high_usage_pred >= low_usage_pred, (
        f"Expected higher or equal addiction score for heavy usage/low sleep "
        f"(got high={high_usage_pred}, low={low_usage_pred})."
    )