from pathlib import Path
import re
import numpy as np
import pandas as pd
import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent

DATASET_CANDIDATES = [
    ROOT_DIR / "data" / "phone_addiction_dataset.csv",
    ROOT_DIR / "data" / "raw" / "phone_addiction_dataset.csv",
    ROOT_DIR / "artifacts" / "raw.csv",
]


def _norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(name).strip().lower()).strip("_")


def _get_dataset_path() -> Path | None:
    for path in DATASET_CANDIDATES:
        if path.exists():
            return path
    return None


def test_dataset_file_exists_and_non_empty():
    data_path = _get_dataset_path()
    assert data_path is not None, "Phone addiction dataset CSV not found in data/ or artifacts/."
    df = pd.read_csv(data_path)
    assert not df.empty, "Dataset is empty."
    assert len(df) > 10, "Dataset has too few rows."


def test_required_columns_and_valid_ranges():
    data_path = _get_dataset_path()
    if data_path is None:
        pytest.skip("Dataset CSV not available in current environment.")

    df = pd.read_csv(data_path)
    assert len(df.columns) >= 3, "Dataset has too few columns."

    norm_map = {_norm(col): col for col in df.columns}
    for expected in ["age", "gender", "location"]:
        assert expected in norm_map, f"Expected column matching '{expected}' not found in {list(df.columns)}"

    age_col = norm_map["age"]
    age_vals = pd.to_numeric(df[age_col], errors="coerce").dropna()
    assert not age_vals.empty
    assert np.isfinite(age_vals).all(), "Age contains non-finite values."
    assert (age_vals >= 0).all() and (age_vals <= 120).all(), (
        f"Age out of [0, 120] range: min={age_vals.min()}, max={age_vals.max()}"
    )

    for key, orig_col in norm_map.items():
        if any(token in key for token in ["hours", "sleep", "usage", "gaming", "social", "work", "study"]):
            vals = pd.to_numeric(df[orig_col], errors="coerce").dropna()
            if not vals.empty:
                assert np.isfinite(vals).all(), f"{orig_col} contains non-finite values."
                assert (vals >= 0).all(), f"{orig_col} has negative values (min={vals.min()})."
                assert (vals <= 24).all(), f"{orig_col} exceeds 24 hours (max={vals.max()})."


def test_usage_to_sleep_ratio_calculation():
    daily_usage = 6.0
    sleep_hours = 6.0
    ratio = daily_usage / max(sleep_hours, 0.1)
    assert ratio == pytest.approx(1.0)

    zero_sleep_ratio = 5.0 / max(0.0, 0.1)
    assert zero_sleep_ratio == pytest.approx(50.0)