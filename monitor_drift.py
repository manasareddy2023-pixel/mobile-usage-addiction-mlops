from __future__ import annotations

import argparse
from datetime import datetime, timezone
import html
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent

REFERENCE_CANDIDATES = [
    ROOT_DIR / "artifacts" / "clean_train.csv",
    ROOT_DIR / "artifacts" / "train.csv",
    ROOT_DIR / "data" / "phone_addiction_dataset.csv",
]

CURRENT_CANDIDATES = [
    ROOT_DIR / "artifacts" / "clean_test.csv",
    ROOT_DIR / "artifacts" / "test.csv",
    ROOT_DIR / "data" / "phone_addiction_dataset.csv",
]

REPORTS_DIR = ROOT_DIR / "reports"
DEFAULT_JSON_PATH = REPORTS_DIR / "drift_report.json"
DEFAULT_HTML_PATH = REPORTS_DIR / "drift_report.html"
DEFAULT_ALERT_PATH = REPORTS_DIR / "drift_alert.md"


def _resolve_path(candidates: list[Path], explicit: str | Path | None = None) -> Path:
    if explicit is not None:
        path = Path(explicit)
        if path.exists():
            return path
        raise FileNotFoundError(f"Dataset not found at: {path}")

    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError("No reference/current dataset found in artifacts/ or data/.")


def _ensure_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    df_copy = df.copy()
    if "Usage_To_Sleep_Ratio" not in df_copy.columns:
        if {"Daily_Usage_Hours", "Sleep_Hours"}.issubset(df_copy.columns):
            usage = pd.to_numeric(df_copy["Daily_Usage_Hours"], errors="coerce")
            sleep = pd.to_numeric(df_copy["Sleep_Hours"], errors="coerce").clip(lower=0.1)
            df_copy["Usage_To_Sleep_Ratio"] = usage / sleep
    return df_copy


def _generate_sample_current_data(ref_df: pd.DataFrame, simulate_drift: bool = False, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    sample_df = ref_df.sample(n=min(len(ref_df), 200), replace=len(ref_df) < 200, random_state=seed).copy()

    if simulate_drift:
        for col in ["Daily_Usage_Hours", "Social_Media_Hours", "Gaming_Hours", "Usage_To_Sleep_Ratio"]:
            if col in sample_df.columns and pd.api.types.is_numeric_dtype(sample_df[col]):
                sample_df[col] = (
                    pd.to_numeric(sample_df[col], errors="coerce") * 1.45 + rng.normal(0.5, 0.2, size=len(sample_df))
                )
        if "Sleep_Hours" in sample_df.columns and pd.api.types.is_numeric_dtype(sample_df["Sleep_Hours"]):
            sample_df["Sleep_Hours"] = (pd.to_numeric(sample_df["Sleep_Hours"], errors="coerce") * 0.75).clip(lower=1.0)
    else:
        for col in sample_df.select_dtypes(include=[np.number]).columns:
            std_val = float(pd.to_numeric(sample_df[col], errors="coerce").std())
            noise_scale = std_val * 0.05 if std_val > 0 else 0.01
            sample_df[col] = pd.to_numeric(sample_df[col], errors="coerce") + rng.normal(0.0, noise_scale, size=len(sample_df))

    return _ensure_engineered_features(sample_df)


def calculate_psi(reference: pd.Series, current: pd.Series, buckets: int = 10) -> float:
    ref_vals = pd.to_numeric(reference, errors="coerce").dropna().to_numpy(dtype=float)
    cur_vals = pd.to_numeric(current, errors="coerce").dropna().to_numpy(dtype=float)

    if len(ref_vals) == 0 or len(cur_vals) == 0:
        return 0.0

    quantiles = np.linspace(0, 100, buckets + 1)
    breakpoints = np.unique(np.percentile(ref_vals, quantiles))
    if len(breakpoints) < 2:
        return 0.0

    ref_counts, _ = np.histogram(ref_vals, bins=breakpoints)
    cur_counts, _ = np.histogram(cur_vals, bins=breakpoints)

    eps = 1e-6
    ref_pct = np.clip(ref_counts / max(len(ref_vals), 1), eps, None)
    cur_pct = np.clip(cur_counts / max(len(cur_vals), 1), eps, None)

    psi = np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct))
    return float(round(psi, 6))


def _write_reports(report: dict[str, Any]) -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    with open(DEFAULT_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    drifted_list = report["drifted_features"]
    status_text = "DRIFT DETECTED" if report["drift_detected"] else "NO SIGNIFICANT DRIFT"

    alert_lines = [
        "# Mobile Usage Addiction Model - Data Drift Report",
        "",
        f"- **Timestamp (UTC):** {report['timestamp_utc']}",
        f"- **Reference Data:** `{report['reference_source']}`",
        f"- **Current Data:** `{report['current_source']}`",
        f"- **PSI Threshold:** `{report['psi_threshold']}`",
        f"- **Status:** **{status_text}**",
        f"- **Drifted Features:** {', '.join(f'`{c}`' for c in drifted_list) if drifted_list else 'None'}",
        "",
        "| Feature | PSI | Drifted | Ref Mean | Cur Mean |",
        "|---|---:|:---:|---:|---:|",
    ]
    for col, m in report["features"].items():
        alert_lines.append(
            f"| `{col}` | {m['psi']:.4f} | {'Yes' if m['drifted'] else 'No'} | {m['ref_mean']:.4f} | {m['cur_mean']:.4f} |"
        )

    with open(DEFAULT_ALERT_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(alert_lines) + "\n")

    rows_html = []
    for col, m in report["features"].items():
        badge = "DRIFTED" if m["drifted"] else "OK"
        rows_html.append(
            f"<tr><td>{html.escape(col)}</td><td>{m['psi']:.4f}</td><td>{badge}</td>"
            f"<td>{m['ref_mean']:.4f}</td><td>{m['cur_mean']:.4f}</td></tr>"
        )

    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>Data Drift Dashboard</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 24px; background: #0f172a; color: #e2e8f0; }}
    table {{ border-collapse: collapse; width: 100%; margin-top: 16px; }}
    th, td {{ border: 1px solid #334155; padding: 10px; text-align: left; }}
    th {{ background: #1e293b; }}
  </style>
</head>
<body>
  <h1>Mobile Usage Addiction - Drift Dashboard</h1>
  <p><strong>Status:</strong> {html.escape(status_text)} | <strong>PSI Threshold:</strong> {report['psi_threshold']}</p>
  <p><strong>Drifted Features:</strong> {html.escape(', '.join(drifted_list) if drifted_list else 'None')}</p>
  <table>
    <thead>
      <tr><th>Feature</th><th>PSI</th><th>Status</th><th>Ref Mean</th><th>Cur Mean</th></tr>
    </thead>
    <tbody>
      {''.join(rows_html)}
    </tbody>
  </table>
</body>
</html>
"""
    with open(DEFAULT_HTML_PATH, "w", encoding="utf-8") as f:
        f.write(html_content)


def monitor_drift(
    reference_path: str | Path | None = None,
    current_path: str | Path | None = None,
    psi_threshold: float = 0.2,
    generate_sample_data: bool = False,
    simulate_drift: bool = False,
) -> dict[str, Any]:
    ref_file = _resolve_path(REFERENCE_CANDIDATES, reference_path)
    ref_df = _ensure_engineered_features(pd.read_csv(ref_file))

    if generate_sample_data or simulate_drift:
        cur_df = _generate_sample_current_data(ref_df, simulate_drift=simulate_drift)
        cur_label = "simulated_drift_sample" if simulate_drift else "normal_sample_data"
    else:
        cur_file = _resolve_path(CURRENT_CANDIDATES, current_path)
        cur_df = _ensure_engineered_features(pd.read_csv(cur_file))
        cur_label = str(cur_file.relative_to(ROOT_DIR)) if cur_file.is_relative_to(ROOT_DIR) else str(cur_file)

    common_numeric_cols = [
        col
        for col in ref_df.select_dtypes(include=[np.number]).columns
        if col in cur_df.select_dtypes(include=[np.number]).columns
    ]

    feature_metrics: dict[str, dict[str, Any]] = {}
    drifted_features: list[str] = []

    for col in common_numeric_cols:
        ref_series = pd.to_numeric(ref_df[col], errors="coerce").dropna()
        cur_series = pd.to_numeric(cur_df[col], errors="coerce").dropna()

        psi_score = calculate_psi(ref_series, cur_series)
        is_drifted = bool(psi_score >= psi_threshold)
        if is_drifted:
            drifted_features.append(col)

        feature_metrics[col] = {
            "psi": psi_score,
            "drifted": is_drifted,
            "ref_mean": round(float(ref_series.mean()), 4) if len(ref_series) else 0.0,
            "cur_mean": round(float(cur_series.mean()), 4) if len(cur_series) else 0.0,
            "ref_std": round(float(ref_series.std()), 4) if len(ref_series) else 0.0,
            "cur_std": round(float(cur_series.std()), 4) if len(cur_series) else 0.0,
        }

    report: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "reference_source": str(ref_file.relative_to(ROOT_DIR)) if ref_file.is_relative_to(ROOT_DIR) else str(ref_file),
        "current_source": cur_label,
        "psi_threshold": psi_threshold,
        "drift_detected": len(drifted_features) > 0,
        "drifted_features": drifted_features,
        "features": feature_metrics,
    }

    _write_reports(report)
    return report


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Monitor data drift for Mobile Usage Addiction model.")
    parser.add_argument("--generate-sample-data", action="store_true", help="Run drift check on simulated normal traffic.")
    parser.add_argument("--simulate-drift", action="store_true", help="Simulate distribution shift to trigger drift alert.")
    parser.add_argument("--psi-threshold", type=float, default=0.2, help="PSI threshold for drift detection.")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    summary = monitor_drift(
        psi_threshold=args.psi_threshold,
        generate_sample_data=args.generate_sample_data,
        simulate_drift=args.simulate_drift,
    )
    print(f"Drift detected: {summary['drift_detected']}")
    print(f"Drifted features: {summary['drifted_features']}")
    print(f"Reports saved to: {DEFAULT_JSON_PATH}, {DEFAULT_HTML_PATH}, {DEFAULT_ALERT_PATH}")