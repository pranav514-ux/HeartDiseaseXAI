
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "processed"

DATASET_PATHS = {
    "dataset1": DATA_DIR / "dataset1_clean.csv",
    "dataset2": DATA_DIR / "dataset2_clean.csv",
}


def load_dataset(dataset_name: str) -> pd.DataFrame:
    """Load an existing cleaned heart disease dataset."""
    if dataset_name not in DATASET_PATHS:
        raise ValueError(
            f"Unknown dataset: {dataset_name}. "
            f"Choose from {list(DATASET_PATHS)}."
        )

    path = DATASET_PATHS[dataset_name]

    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}")

    return pd.read_csv(path)


def split_features_target(
    df: pd.DataFrame,
    target_column: str = "target",
):
    """Separate input features from the target labels."""
    if target_column not in df.columns:
        raise ValueError(
            f"Target column '{target_column}' is missing."
        )

    X = df.drop(columns=[target_column])
    y = df[target_column]

    return X, y
