# src/data_ingestion.py
import os
from dataclasses import dataclass
import pandas as pd
from sklearn.model_selection import train_test_split


@dataclass
class DataIngestionConfig:
    raw_data_path: str = os.path.join("artifacts", "raw.csv")
    train_data_path: str = os.path.join("artifacts", "train.csv")
    test_data_path: str = os.path.join("artifacts", "test.csv")


class DataIngestion:
    def __init__(self, config: DataIngestionConfig = DataIngestionConfig()):
        self.config = config

    def initiate_data_ingestion(
        self,
        source_path: str = "data/phone_addiction_dataset.csv",
        test_size: float = 0.2,
        random_state: int = 42,
    ):
        df = pd.read_csv(source_path)

        os.makedirs(os.path.dirname(self.config.raw_data_path), exist_ok=True)
        df.to_csv(self.config.raw_data_path, index=False)

        train_df, test_df = train_test_split(
            df, test_size=test_size, random_state=random_state
        )
        train_df.to_csv(self.config.train_data_path, index=False)
        test_df.to_csv(self.config.test_data_path, index=False)

        return self.config.train_data_path, self.config.test_data_path


if __name__ == "__main__":
    ingestion = DataIngestion()
    train_path, test_path = ingestion.initiate_data_ingestion()
    print(f"Saved train -> {train_path}, test -> {test_path}")