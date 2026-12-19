"""Keep dashboard metrics paired with the exact serving files."""

import csv
from hashlib import sha256

from networksecurity.constant.training_pipeline import MODEL_FILE_NAME, PREPROCESSOR_FILE_NAME
from networksecurity.utils.main_utils.utils import read_yaml_file, write_yaml_file


def fingerprints(directory):
    return {
        f: sha256((directory / f).read_bytes()).hexdigest()
        for f in (MODEL_FILE_NAME, PREPROCESSOR_FILE_NAME)
    }


def publish_metadata(directory, run):
    report = read_yaml_file(run / "evaluation.yaml")
    version = read_yaml_file(run / "version.yaml")
    with (run / "importance.csv").open(encoding="utf8") as stream:
        importance = {row["feature"]: float(row["mean_drop"]) for row in csv.DictReader(stream)}
    from pathlib import Path

    from networksecurity.components.schema import read_csv
    from networksecurity.constant.training_pipeline import TARGET_COLUMN

    train = read_csv(Path(version["source"]) / "train.csv").drop(columns=[TARGET_COLUMN])
    baseline = {
        name: [float((train[name].dropna() == i).mean()) for i in (-1, 0, 1)] for name in train
    }
    write_yaml_file(
        directory / "dashboard.yaml",
        {
            "files": fingerprints(directory),
            "baseline": baseline,
            "version": version["version"],
            "winner": report["winner"],
            "accuracy": report["accuracy"],
            "metrics": report["test"],
            "matrix": report["confusion_matrix"],
            "rows": report["test_rows"],
            "folds": report["folds"],
            "importance": importance,
            "models": {k: v["cv_f1"] for k, v in report["models"].items()},
        },
    )
