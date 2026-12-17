"""Download and prepare the public Telco Customer Churn dataset."""

from __future__ import annotations

from pathlib import Path
from urllib.request import urlopen

import pandas as pd

DATASET_URL = (
    "https://raw.githubusercontent.com/alexeygrigorev/mlbookcamp-code/master/"
    "chapter-03-churn-prediction/WA_Fn-UseC_-Telco-Customer-Churn.csv"
)
TARGET = "Churn"
DROP_COLUMNS = ("customerID",)


def load_dataset(path: Path | str | None = None, download: bool = True) -> pd.DataFrame:
    """Load the Telco CSV, downloading it to data/raw when it is not present."""
    csv_path = Path(path) if path else Path("data/raw/telco_customer_churn.csv")
    if not csv_path.exists():
        if not download:
            raise FileNotFoundError(f"Dataset not found: {csv_path}")
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(DATASET_URL, timeout=30) as response:
            csv_path.write_bytes(response.read())

    frame = pd.read_csv(csv_path)
    required = {TARGET, "TotalCharges", "customerID"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")

    frame["TotalCharges"] = pd.to_numeric(frame["TotalCharges"], errors="coerce")
    frame = frame.dropna(subset=[TARGET]).copy()
    frame[TARGET] = frame[TARGET].map({"Yes": 1, "No": 0})
    if frame[TARGET].isna().any():
        raise ValueError("Churn target must contain only 'Yes' or 'No'.")
    return frame


def split_features_target(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Separate model inputs and binary churn target."""
    if TARGET not in frame:
        raise ValueError(f"Required target column '{TARGET}' is missing.")
    features = frame.drop(columns=[TARGET, *DROP_COLUMNS], errors="ignore")
    return features, frame[TARGET].astype(int)
