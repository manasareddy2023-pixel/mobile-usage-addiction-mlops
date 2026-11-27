# src/feature_engineering.py
import os
import pickle
from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


@dataclass
class FeatureEngineeringConfig:
    preprocessor_path: str = os.path.join("artifacts", "preprocessor.pkl")
    train_features_path: str = os.path.join("artifacts", "train_features.npz")
    test_features_path: str = os.path.join("artifacts", "test_features.npz")


class FeatureEngineering:
    def __init__(self, config: FeatureEngineeringConfig = FeatureEngineeringConfig()):
        self.config = config
        self.target_col = "Addiction_Level"

    def add_domain_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()

        # Example derived features if matching columns exist
        if {"Daily_Usage_Hours", "Sleep_Hours"}.issubset(df.columns):
            df["Usage_To_Sleep_Ratio"] = df["Daily_Usage_Hours"] / (
                df["Sleep_Hours"].replace(0, np.nan)
            )

        if {"Social_Media_Hours", "Gaming_Hours"}.issubset(df.columns):
            df["Leisure_Screen_Hours"] = df["Social_Media_Hours"] + df["Gaming_Hours"]

        return df

    def build_preprocessor(self, X: pd.DataFrame) -> ColumnTransformer:
        num_cols = X.select_dtypes(include=["int64", "float64", "int32", "float32"]).columns.tolist()
        cat_cols = X.select_dtypes(include=["object", "category", "string"]).columns.tolist()

        num_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )

        cat_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )

        return ColumnTransformer(
            transformers=[
                ("num", num_pipeline, num_cols),
                ("cat", cat_pipeline, cat_cols),
            ],
            remainder="drop",
        )

    def initiate_feature_engineering(self, clean_train_path: str, clean_test_path: str):
        train_df = self.add_domain_features(pd.read_csv(clean_train_path))
        test_df = self.add_domain_features(pd.read_csv(clean_test_path))

        X_train = train_df.drop(columns=[self.target_col])
        y_train = train_df[self.target_col].to_numpy()

        X_test = test_df.drop(columns=[self.target_col])
        y_test = test_df[self.target_col].to_numpy()

        preprocessor = self.build_preprocessor(X_train)
        X_train_proc = preprocessor.fit_transform(X_train)
        X_test_proc = preprocessor.transform(X_test)

        os.makedirs(os.path.dirname(self.config.preprocessor_path), exist_ok=True)
        with open(self.config.preprocessor_path, "wb") as f:
            pickle.dump(preprocessor, f)

        np.savez(self.config.train_features_path, X=X_train_proc, y=y_train)
        np.savez(self.config.test_features_path, X=X_test_proc, y=y_test)

        return (
            self.config.train_features_path,
            self.config.test_features_path,
            self.config.preprocessor_path,
        )


if __name__ == "__main__":
    fe = FeatureEngineering()
    tr_f, te_f, prep_p = fe.initiate_feature_engineering(
        "artifacts/clean_train.csv", "artifacts/clean_test.csv"
    )
    print(f"Features saved -> {tr_f}, {te_f}, preprocessor -> {prep_p}")