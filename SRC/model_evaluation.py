import json
import os
import pickle
from dataclasses import dataclass
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


@dataclass
class ModelEvaluationConfig:
    best_model_path: str = os.path.join("artifacts", "best_model.pkl")
    report_path: str = os.path.join("reports", "evaluation_report.json")


class ModelEvaluation:
    def __init__(self, config: ModelEvaluationConfig = ModelEvaluationConfig()):
        self.config = config

    def initiate_model_evaluation(self, test_features_path: str, model_paths: dict):
        data = np.load(test_features_path)
        X_test, y_test = data["X"], data["y"]

        report = {}
        best_r2 = float("-inf")
        best_model = None
        best_model_name = None

        for name, path in model_paths.items():
            with open(path, "rb") as f:
                model = pickle.load(f)

            preds = model.predict(X_test)
            r2 = float(r2_score(y_test, preds))
            mae = float(mean_absolute_error(y_test, preds))
            rmse = float(np.sqrt(mean_squared_error(y_test, preds)))

            report[name] = {
                "r2_score": round(r2, 4),
                "mae": round(mae, 4),
                "rmse": round(rmse, 4),
            }

            if r2 > best_r2:
                best_r2 = r2
                best_model = model
                best_model_name = name

        os.makedirs(os.path.dirname(self.config.best_model_path), exist_ok=True)
        if best_model is not None:
            with open(self.config.best_model_path, "wb") as f:
                pickle.dump(best_model, f)

        summary = {
            "best_model": best_model_name,
            "best_r2_score": round(best_r2, 4),
            "metrics": report,
        }

        os.makedirs(os.path.dirname(self.config.report_path), exist_ok=True)
        with open(self.config.report_path, "w") as f:
            json.dump(summary, f, indent=2)

        return summary


if __name__ == "__main__":
    evaluator = ModelEvaluation()
    paths = {
        "ridge": "artifacts/models/ridge.pkl",
        "random_forest": "artifacts/models/random_forest.pkl",
        "gradient_boosting": "artifacts/models/gradient_boosting.pkl",
    }
    res = evaluator.initiate_model_evaluation("artifacts/test_features.npz", paths)
    print(json.dumps(res, indent=2))