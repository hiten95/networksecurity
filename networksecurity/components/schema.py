"""Validation rules shared by CSV upload, ingestion and split validation."""

import pandas as pd

from networksecurity.constant.training_pipeline import SCHEMA_FILE_PATH, TARGET_COLUMN
from networksecurity.utils.main_utils.utils import read_yaml_file


def schema_columns() -> list[str]:
    schema = read_yaml_file(SCHEMA_FILE_PATH)
    columns = [key for entry in schema["columns"] for key in entry]
    if len(columns) != len(set(columns)) or TARGET_COLUMN not in columns:
        raise ValueError("Invalid schema: duplicate columns or missing target")
    return columns


def normalize(data: pd.DataFrame) -> pd.DataFrame:
    columns = schema_columns()
    if data.empty:
        raise ValueError("Dataset is empty")
    if not data.columns.is_unique or set(data.columns) != set(columns):
        missing = sorted(set(columns) - set(data.columns))
        extra = sorted(set(data.columns) - set(columns))
        raise ValueError(
            f"Schema mismatch: missing={missing}, extra={extra}. Check duplicate names."
        )
    frame = data[columns].replace(r"(?i)^\s*(na|nan|null)?\s*$", float("nan"), regex=True)
    for name in columns:
        values = pd.to_numeric(frame[name], errors="raise")
        if name == TARGET_COLUMN:
            if not values.isin([-1, 1]).all():
                raise ValueError("Result must be -1 or 1 and cannot be missing")
        elif not values.dropna().isin([-1, 0, 1]).all():
            raise ValueError(f"Invalid feature code in {name}")
        frame[name] = values
    return frame


def read_csv(path):
    import csv

    with open(path, encoding="utf-8-sig", newline="") as stream:
        header = next(csv.reader(stream), [])
    if len(header) != len(set(header)):
        raise ValueError("Duplicate column names")
    return normalize(pd.read_csv(path, keep_default_na=False))
