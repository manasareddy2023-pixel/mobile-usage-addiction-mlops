from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any

import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent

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

REPORT_CANDIDATES = [
    ROOT_DIR / "reports" / "evaluation_report.json",
    ROOT_DIR / "artifacts" / "evaluation_report.json",
    ROOT_DIR / "reports" / "metrics.json",
]

DRIFT_REPORT_CANDIDATES = [
    ROOT_DIR / "reports" / "drift_report.json",
    ROOT_DIR / "artifacts" / "drift_report.json",
]

DATASET_CANDIDATES = [
    ROOT_DIR / "data" / "phone_addiction_dataset.csv",
    ROOT_DIR / "data" / "raw" / "phone_addiction_dataset.csv",
    ROOT_DIR / "artifacts" / "raw.csv",
]

DEFAULT_LOCATIONS = ["Urban", "Suburban", "Rural", "Aaronfurt"]
DEFAULT_GENDERS = ["Female", "Male", "Other"]


def _first_existing(candidates: list[Path]) -> Path | None:
    for path in candidates:
        if path.exists():
            return path
    return None


@st.cache_data
def load_reference_data() -> pd.DataFrame | None:
    data_path = _first_existing(DATASET_CANDIDATES)
    if data_path is None:
        return None
    try:
        return pd.read_csv(data_path)
    except Exception:
        return None


@st.cache_resource
def load_model_and_preprocessor() -> tuple[Any | None, Any | None, str | None, float]:
    model_path = _first_existing(MODEL_CANDIDATES)
    if model_path is None:
        return None, None, None, 0.0

    size_mb = model_path.stat().st_size / (1024 * 1024)
    model = joblib.load(model_path)
    prep_path = _first_existing(PREPROCESSOR_CANDIDATES)
    preprocessor = joblib.load(prep_path) if prep_path is not None else None
    return model, preprocessor, str(model_path.relative_to(ROOT_DIR)), size_mb


def _load_json_report(candidates: list[Path]) -> dict[str, Any] | None:
    path = _first_existing(candidates)
    if path is None:
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _extract_champion_metadata(
    eval_data: dict[str, Any] | None, model: Any, model_rel_path: str | None
) -> dict[str, Any]:
    champion_name = type(model).__name__ if model is not None else "Champion Model"
    val_metric = "N/A"
    test_metric = "N/A"
    rationale = (
        "Selected as production champion based on lowest validation/test error and highest generalization stability."
    )
    benchmark_rows: list[dict[str, Any]] = []

    if isinstance(eval_data, dict):
        for key in ["best_model", "champion_model", "model_name"]:
            if isinstance(eval_data.get(key), str) and eval_data[key].strip():
                champion_name = eval_data[key].strip()
                break

        if isinstance(eval_data.get("selection_rationale"), str) and eval_data["selection_rationale"].strip():
            rationale = eval_data["selection_rationale"].strip()

        for key in ["val_r2", "validation_r2", "val_score", "r2_score", "r2"]:
            if isinstance(eval_data.get(key), (int, float)):
                val_metric = f"{float(eval_data[key]):.4f}"
                break

        for key in ["test_r2", "test_score", "rmse", "mae"]:
            if isinstance(eval_data.get(key), (int, float)):
                prefix = f"{key.upper()}: " if key in {"rmse", "mae"} else ""
                test_metric = f"{prefix}{float(eval_data[key]):.4f}"
                break

        models_section = eval_data.get("models") or eval_data.get("results") or eval_data.get("metrics")
        if isinstance(models_section, dict):
            for m_name, m_vals in models_section.items():
                if isinstance(m_vals, dict):
                    row = {"Model": m_name}
                    for k, v in m_vals.items():
                        row[k] = round(float(v), 4) if isinstance(v, (int, float)) else v
                    benchmark_rows.append(row)
                    if m_name.lower() == champion_name.lower():
                        if val_metric == "N/A":
                            for k in ["val_r2", "r2", "r2_score"]:
                                if isinstance(m_vals.get(k), (int, float)):
                                    val_metric = f"{float(m_vals[k]):.4f}"
                                    break
                        if test_metric == "N/A":
                            for k in ["test_r2", "rmse", "mae"]:
                                if isinstance(m_vals.get(k), (int, float)):
                                    prefix = f"{k.upper()}: " if k in {"rmse", "mae"} else ""
                                    test_metric = f"{prefix}{float(m_vals[k]):.4f}"
                                    break

    if model_rel_path and champion_name == "Best Model":
        champion_name = type(model).__name__

    return {
        "champion_name": champion_name,
        "val_metric": val_metric,
        "test_metric": test_metric,
        "rationale": rationale,
        "benchmark_rows": benchmark_rows,
    }


def _build_input_dataframe(
    age: int,
    gender: str,
    location: str,
    daily_usage_hours: float,
    sleep_hours: float,
    screen_on_time: float,
    social_media_hours: float,
    gaming_hours: float,
    work_study_hours: float,
    intellectual_performance: float,
    ref_df: pd.DataFrame | None,
) -> pd.DataFrame:
    usage_to_sleep_ratio = round(float(daily_usage_hours) / max(float(sleep_hours), 0.1), 4)

    row: dict[str, Any] = {
        "Age": int(age),
        "Gender": str(gender),
        "Location": str(location),
        "Daily_Usage_Hours": float(daily_usage_hours),
        "Sleep_Hours": float(sleep_hours),
        "Screen_On_Time": float(screen_on_time),
        "Social_Media_Hours": float(social_media_hours),
        "Gaming_Hours": float(gaming_hours),
        "Work_Study_Hours": float(work_study_hours),
        "Intellectual_Performance": float(intellectual_performance),
        "Usage_To_Sleep_Ratio": usage_to_sleep_ratio,
    }

    if ref_df is not None:
        for col in ref_df.columns:
            if col not in row:
                if pd.api.types.is_numeric_dtype(ref_df[col]):
                    non_null = ref_df[col].dropna()
                    row[col] = float(non_null.median()) if not non_null.empty else 0.0
                else:
                    mode_vals = ref_df[col].mode(dropna=True)
                    row[col] = str(mode_vals.iloc[0]) if not mode_vals.empty else ""

    return pd.DataFrame([row])


def _predict_with_latency(model: Any, preprocessor: Any | None, input_df: pd.DataFrame) -> tuple[float, float]:
    start = time.perf_counter()
    features = (
        preprocessor.transform(input_df)
        if preprocessor is not None
        else input_df.select_dtypes(include=[np.number]).fillna(0.0)
    )
    pred = model.predict(features)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    score = float(np.asarray(pred).reshape(-1)[0])
    return score, elapsed_ms


def _classify_addiction_level(score: float) -> str:
    if score < 4.0:
        return "Low Addiction Risk"
    if score < 7.0:
        return "Moderate Addiction Risk"
    return "High Addiction Risk"


def main() -> None:
    st.set_page_config(
        page_title="MLOps Platform — Mobile Usage Addiction",
        page_icon="📱",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    if "inference_logs" not in st.session_state:
        st.session_state.inference_logs = []
    if "last_latency_ms" not in st.session_state:
        st.session_state.last_latency_ms = None

    ref_df = load_reference_data()
    model, preprocessor, model_rel_path, size_mb = load_model_and_preprocessor()
    eval_data = _load_json_report(REPORT_CANDIDATES)
    drift_data = _load_json_report(DRIFT_REPORT_CANDIDATES)
    meta = _extract_champion_metadata(eval_data, model, model_rel_path)

    with st.sidebar:
        st.markdown("## 📱 MLOps Platform")
        st.caption("Automated Champion Model Serving")
        st.divider()
        st.markdown("#### 🏆 Active Champion")
        st.info(f"**Model:** {meta['champion_name']}")

        m1, m2 = st.columns(2)
        m1.metric("Val Score", meta["val_metric"])
        m2.metric("Test Score", meta["test_metric"])

        m3, m4 = st.columns(2)
        latency_str = (
            f"{st.session_state.last_latency_ms:.2f} ms"
            if st.session_state.last_latency_ms is not None
            else "Ready"
        )
        m3.metric("Latency", latency_str)
        m4.metric("Size", f"{size_mb:.3f} MB" if model is not None else "N/A")

        with st.expander("Selection Rationale", expanded=False):
            st.write(meta["rationale"])
            if model_rel_path:
                st.caption(f"Artifact: `{model_rel_path}`")

        st.divider()
        st.markdown("#### 📈 Live Monitoring")
        st.caption(f"Logged Inferences: **{len(st.session_state.inference_logs)}**")
        if st.session_state.inference_logs:
            latest = st.session_state.inference_logs[-1]
            st.write(f"Latest Score: **{latest['Predicted_Score']}** ({latest['Risk_Level']})")

    if model is None:
        st.title("Mobile Usage Addiction Level Prediction")
        st.error(
            "Trained model file not found under artifacts/. Please run `dvc repro` first so model artifacts are generated."
        )
        return

    tab_inference, tab_lineage, tab_drift = st.tabs(
        ["📱 Live Inference", "📊 Model Lineage & Metrics", "🛡️ Data Drift & Monitoring"]
    )

    with tab_inference:
        st.title("Mobile Usage Addiction Level Prediction")
        st.write(
            "Provide the user mobile usage metrics below to receive real-time addiction level predictions from the production champion model:"
        )

        gender_options = DEFAULT_GENDERS
        if ref_df is not None and "Gender" in ref_df.columns:
            g_vals = sorted({str(v) for v in ref_df["Gender"].dropna().tolist() if str(v).strip()})
            if g_vals:
                gender_options = g_vals

        location_options = DEFAULT_LOCATIONS
        if ref_df is not None and "Location" in ref_df.columns:
            l_vals = sorted({str(v) for v in ref_df["Location"].dropna().tolist() if str(v).strip()})
            if l_vals:
                location_options = l_vals

        c1, c2 = st.columns(2)
        with c1:
            age = st.slider("Age", min_value=5, max_value=80, value=18, step=1)
            daily_usage_hours = st.slider(
                "Daily Usage Hours", min_value=0.0, max_value=18.0, value=5.50, step=0.25
            )
            sleep_hours = st.slider(
                "Sleep Hours", min_value=1.0, max_value=14.0, value=6.50, step=0.25
            )
            screen_on_time = st.slider(
                "Screen Time / Daily Checks", min_value=1.0, max_value=300.0, value=75.0, step=1.0
            )
            gender = st.selectbox("Gender", options=gender_options, index=0)

        with c2:
            social_media_hours = st.slider(
                "Social Media Hours", min_value=0.0, max_value=12.0, value=2.50, step=0.25
            )
            gaming_hours = st.slider(
                "Gaming Hours", min_value=0.0, max_value=12.0, value=1.00, step=0.25
            )
            work_study_hours = st.slider(
                "Work / Study Hours", min_value=0.0, max_value=14.0, value=3.00, step=0.25
            )
            intellectual_performance = st.slider(
                "Intellectual Performance", min_value=0.0, max_value=100.0, value=5.0, step=0.5
            )
            location = st.selectbox("Location", options=location_options, index=0)

        ratio_val = round(float(daily_usage_hours) / max(float(sleep_hours), 0.1), 2)
        st.caption(f"Engineered Feature — Usage to Sleep Ratio: `{ratio_val:.2f}`")

        if st.button("Predict Addiction Level", type="primary"):
            input_df = _build_input_dataframe(
                age=age,
                gender=gender,
                location=location,
                daily_usage_hours=daily_usage_hours,
                sleep_hours=sleep_hours,
                screen_on_time=screen_on_time,
                social_media_hours=social_media_hours,
                gaming_hours=gaming_hours,
                work_study_hours=work_study_hours,
                intellectual_performance=intellectual_performance,
                ref_df=ref_df,
            )
            score, elapsed_ms = _predict_with_latency(model, preprocessor, input_df)
            st.session_state.last_latency_ms = elapsed_ms
            risk_label = _classify_addiction_level(score)

            st.success(
                f"Predicted Addiction Score: **{score:.2f}** ({risk_label}) — Latency: `{elapsed_ms:.2f} ms`"
            )

            st.session_state.inference_logs.append(
                {
                    "Timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
                    "Age": age,
                    "Daily_Usage_Hours": daily_usage_hours,
                    "Sleep_Hours": sleep_hours,
                    "Usage_To_Sleep_Ratio": ratio_val,
                    "Predicted_Score": round(score, 2),
                    "Risk_Level": risk_label,
                    "Latency_ms": round(elapsed_ms, 2),
                }
            )

        if st.session_state.inference_logs:
            st.divider()
            st.subheader("Logged Inferences")
            st.dataframe(pd.DataFrame(st.session_state.inference_logs), use_container_width=True)

    with tab_lineage:
        st.subheader("Model Lineage & Benchmark Metrics")
        st.write(f"**Champion Artifact:** `{model_rel_path}` | **Model Class:** `{meta['champion_name']}`")
        st.write(f"**Preprocessor Loaded:** `{'Yes' if preprocessor is not None else 'No'}`")

        if meta["benchmark_rows"]:
            st.dataframe(pd.DataFrame(meta["benchmark_rows"]), use_container_width=True)

        if eval_data:
            with st.expander("Full Evaluation Report JSON", expanded=True):
                st.json(eval_data)
        else:
            st.info("Evaluation report JSON not found in `reports/` or `artifacts/`.")

    with tab_drift:
        st.subheader("Data Drift & Monitoring")
        if drift_data:
            drift_flag = bool(drift_data.get("drift_detected", False))
            drifted_cols = drift_data.get("drifted_features", [])
            if drift_flag:
                st.warning(
                    f"Drift Alert Triggered — PSI Threshold `{drift_data.get('psi_threshold', 0.2)}` exceeded on: "
                    f"**{', '.join(drifted_cols)}**"
                )
            else:
                st.success("No significant distribution shift detected against training baseline.")

            features_map = drift_data.get("features", {})
            if isinstance(features_map, dict) and features_map:
                rows = [{"Feature": k, **v} for k, v in features_map.items() if isinstance(v, dict)]
                if rows:
                    st.dataframe(pd.DataFrame(rows), use_container_width=True)
        else:
            st.info(
                "Drift report not found yet. Run `python src/monitor_drift.py --generate-sample-data` to generate `reports/drift_report.json`."
            )


if __name__ == "__main__":
    main()