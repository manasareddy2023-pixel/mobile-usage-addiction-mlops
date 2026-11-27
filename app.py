from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Mobile Usage Addiction Level Predictor",
    page_icon="📱",
    layout="wide",
)

ROOT_DIR = Path(__file__).resolve().parent


@st.cache_resource
def load_artifacts():
    preprocessor = None
    for prep_path in [
        ROOT_DIR / "artifacts" / "preprocessor.pkl",
        ROOT_DIR / "artifacts" / "preprocessing.pkl",
    ]:
        if prep_path.exists():
            preprocessor = joblib.load(prep_path)
            break

    model = None
    for model_path in [
        ROOT_DIR / "artifacts" / "best_model.pkl",
        ROOT_DIR / "artifacts" / "models" / "random_forest.pkl",
        ROOT_DIR / "artifacts" / "models" / "gradient_boosting.pkl",
        ROOT_DIR / "artifacts" / "models" / "ridge.pkl",
    ]:
        if model_path.exists():
            model = joblib.load(model_path)
            break

    report = None
    for report_path in [
        ROOT_DIR / "reports" / "evaluation_report.json",
        ROOT_DIR / "reports" / "metrics.json",
    ]:
        if report_path.exists():
            with open(report_path, "r", encoding="utf-8") as f:
                report = json.load(f)
            break

    dataset_df = None
    for data_path in [
        ROOT_DIR / "data" / "phone_addiction_dataset.csv",
        ROOT_DIR / "data" / "raw" / "phone_addiction_dataset.csv",
    ]:
        if data_path.exists():
            dataset_df = pd.read_csv(data_path)
            break

    return preprocessor, model, report, dataset_df


def build_input_dataframe(df_ref: pd.DataFrame | None, inputs: dict) -> pd.DataFrame:
    row = dict(inputs)
    if df_ref is not None:
        for col in df_ref.columns:
            if col not in row:
                if pd.api.types.is_numeric_dtype(df_ref[col]):
                    row[col] = float(df_ref[col].median()) if not df_ref[col].dropna().empty else 0.0
                else:
                    mode_vals = df_ref[col].mode(dropna=True)
                    row[col] = str(mode_vals.iloc[0]) if not mode_vals.empty else ""
    return pd.DataFrame([row])


def align_features(X, preprocessor):
    if preprocessor is not None:
        return preprocessor.transform(X)
    return X.select_dtypes(include=[np.number]).fillna(0)


st.title("📱 Mobile Usage Addiction Level Prediction")
st.caption("End-to-End ML + DVC + Docker Deployment")

preprocessor, model, report, dataset_df = load_artifacts()

if model is None:
    st.error(
        "Trained model file not found under `artifacts/`. "
        "Please run `dvc repro` first so model artifacts are generated."
    )
    st.stop()

if report:
    with st.expander("📊 Model Evaluation Summary", expanded=False):
        if "best_model" in report:
            st.write(f"**Best Model:** `{report['best_model']}` | **Best R² Score:** `{report.get('best_r2_score', 'N/A')}`")
        st.json(report)

st.subheader("Enter User Mobile Usage Details")

col1, col2, col3 = st.columns(3)

with col1:
    age = st.number_input("Age", min_value=8, max_value=90, value=18, step=1)
    gender_options = (
        sorted(dataset_df["Gender"].dropna().astype(str).unique().tolist())
        if dataset_df is not None and "Gender" in dataset_df.columns
        else ["Female", "Male", "Other"]
    )
    gender = st.selectbox("Gender", options=gender_options)
    location_options = (
        sorted(dataset_df["Location"].dropna().astype(str).unique().tolist())
        if dataset_df is not None and "Location" in dataset_df.columns
        else ["Urban", "Suburban", "Rural"]
    )
    location = st.selectbox("Location", options=location_options)

with col2:
    daily_usage_hours = st.number_input(
        "Daily Usage Hours", min_value=0.0, max_value=24.0, value=5.5, step=0.1
    )
    sleep_hours = st.number_input(
        "Sleep Hours", min_value=0.0, max_value=18.0, value=6.5, step=0.1
    )
    screen_on_time = st.number_input(
        "Screen Time / Daily Checks", min_value=0.0, max_value=500.0, value=75.0, step=1.0
    )

with col3:
    social_media_hours = st.number_input(
        "Social Media Hours", min_value=0.0, max_value=20.0, value=2.5, step=0.1
    )
    gaming_hours = st.number_input(
        "Gaming Hours", min_value=0.0, max_value=20.0, value=1.0, step=0.1
    )
    work_study_hours = st.number_input(
        "Work / Study Hours", min_value=0.0, max_value=20.0, value=3.0, step=0.1
    )
    intellectual_performance = st.number_input(
        "Intellectual Performance", min_value=0.0, max_value=10.0, value=5.0, step=0.5
    )

usage_to_sleep_ratio = daily_usage_hours / max(sleep_hours, 0.1)

user_inputs = {
    "Age": age,
    "Gender": gender,
    "Location": location,
    "Daily_Usage_Hours": daily_usage_hours,
    "Sleep_Hours": sleep_hours,
    "Screen_On_Time": screen_on_time,
    "Social_Media_Hours": social_media_hours,
    "Gaming_Hours": gaming_hours,
    "Work_Study_Hours": work_study_hours,
    "Intellectual_Performance": intellectual_performance,
    "Usage_To_Sleep_Ratio": usage_to_sleep_ratio,
}

if st.button("Predict Addiction Level", type="primary"):
    try:
        input_df = build_input_dataframe(dataset_df, user_inputs)
        X_ready = align_features(input_df, preprocessor)
        prediction = model.predict(X_ready)[0]

        st.success(f"### Predicted Addiction Score / Level: `{round(float(prediction), 2)}`")

        score_val = float(prediction)
        if score_val >= 7.5:
            st.warning("High mobile usage risk detected. Consider setting daily screen-time limits and improving sleep routine.")
        elif score_val >= 4.5:
            st.info("Moderate mobile usage level. Balanced breaks can help keep usage steady.")
        else:
            st.success("Low mobile usage risk. Healthy balance maintained.")
    except Exception as exc:
        st.error(f"Prediction failed: {exc}")
        st.info(
            "Tip: If your preprocessor expects specific raw column names, check `src/feature_engineering.py` "
            "and align the `user_inputs` dictionary keys in `app.py`."
        )