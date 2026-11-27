# src/model_building.py
import os
import pickle
from dataclasses import dataclass
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge


@dataclass
class ModelBuildingConfig:
    models_dir: str = os.path.join("artifacts", "models")


class ModelBuilding:
    def __init__(self, config: ModelBuildingConfig = ModelBuildingConfig()):
        self.config = config

    def get_models(self) -> dict:
        return {
            "ridge": Ridge(alpha=1.0),
            "random_forest": RandomForestRegressor(
                n_estimators=150, random_state=42, n_jobs=-1
            ),
            "gradient_boosting": GradientBoostingRegressor(random_state=42),
        }

    def initiate_model_building(self, train_features_path: str):
        data = np.load(train_features_path)
        X_train, y_train = data["X"], data["y"]

        os.makedirs(self.config.models_dir, exist_ok=True)
        saved_models = {}

        for name, model in self.get_models().items():
            model.fit(X_train, y_train)
            model_path = os.path.join(self.config.models_dir, f"{name}.pkl")
            with open(model_path, "wb") as f:
                pickle.dump(model, f)
            saved_models[name] = model_path

        return saved_models


if __name__ == "__main__":
    builder = ModelBuilding()
    models = builder.initiate_model_building("artifacts/train_features.npz")
    print("Trained & saved models:", models)