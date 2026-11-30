import pandas as pd

from .config import DATA_PATH, TARGET


def load_data(path: str | None = None) -> pd.DataFrame:
    frame = pd.read_csv(path or DATA_PATH)
    missing = set([TARGET, "age", "sex", "bmi", "children", "smoker", "region"]) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    return frame


def validate_data(frame: pd.DataFrame) -> pd.DataFrame:
    numeric = ["age", "bmi", "children", "charges"]
    if frame[numeric].isna().any().any():
        raise ValueError("Numeric feature contains missing values")
    if (frame["bmi"] <= 0).any() or (frame["age"] < 0).any():
        raise ValueError("Invalid age or BMI value")
    return frame
