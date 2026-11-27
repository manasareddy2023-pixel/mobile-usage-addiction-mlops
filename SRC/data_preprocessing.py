# src/data_preprocessing.py
import os
from dataclasses import dataclass
import pandas as pd


@dataclass
class DataPreprocessingConfig:
    clean_train_path: str = os.path.join("artifacts", "clean_train.csv")
    clean_test_path: str = os.path.join("artifacts", "clean_test.csv")


class DataPreprocessing:
    def __init__(self, config: DataPreprocessingConfig = DataPreprocessingConfig()):
        self.config = config
        self.drop_cols = ["Name", "Location"]

    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()

        # Fix column spelling typo if present
        if "Interllectual_Performance" in df.columns:
            df = df.rename(
                columns={"Interllectual_Performance": "Intellectual_Performance"}
            )

        # Strip whitespace from string columns
        obj_cols = df.select_dtypes(include=["object", "string"]).columns
        for col in obj_cols:
            df[col] = df[col].astype(str).str.strip()
            df.loc[df[col].isin(["", "nan", "None", "null"]), col] = pd.NA

        # Drop duplicates
        df = df.drop_duplicates().reset_index(drop=True)

        # Drop high-cardinality identifier columns
        existing_drops = [c for c in self.drop_cols if c in df.columns]
        if existing_drops:
            df = df.drop(columns=existing_drops)

        return df

    def initiate_data_preprocessing(self, train_path: str, test_path: str):
        train_df = self.clean_data(pd.read_csv(train_path))
        test_df = self.clean_data(pd.read_csv(test_path))

        os.makedirs(os.path.dirname(self.config.clean_train_path), exist_ok=True)
        train_df.to_csv(self.config.clean_train_path, index=False)
        test_df.to_csv(self.config.clean_test_path, index=False)

        return self.config.clean_train_path, self.config.clean_test_path


if __name__ == "__main__":
    prep = DataPreprocessing()
    tr, te = prep.initiate_data_preprocessing("artifacts/train.csv", "artifacts/test.csv")
    print(f"Cleaned train -> {tr}, test -> {te}")