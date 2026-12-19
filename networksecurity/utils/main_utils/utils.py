import pickle
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import yaml
from sklearn.model_selection import GridSearchCV, StratifiedKFold

type FilePath = str | Path


@contextmanager
def _atomic_output(file_path: FilePath):
    """Publish a complete artifact only after serialization succeeds."""
    path = Path(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        try:
            yield stream
            stream.close()
            temp.replace(path)
        finally:
            stream.close()
            temp.unlink(missing_ok=True)


def read_yaml_file(file_path: FilePath) -> dict:
    content = yaml.safe_load(Path(file_path).read_text(encoding="utf-8"))
    if content is None:
        return {}
    if not isinstance(content, dict):
        raise ValueError("Expected a YAML mapping")
    return content


def write_yaml_file(file_path: FilePath, content: dict, replace: bool = False) -> None:
    """Always replace atomically. The legacy replace argument is accepted for callers."""
    with _atomic_output(file_path) as stream:
        yaml.safe_dump(content, stream, encoding="utf-8", sort_keys=False, allow_unicode=True)


def save_numpy_array_data(file_path: FilePath, array: np.ndarray) -> None:
    with _atomic_output(file_path) as stream:
        np.save(stream, array, allow_pickle=False)


def load_numpy_array_data(file_path: FilePath) -> np.ndarray:
    return np.load(file_path, allow_pickle=False)


def save_object(file_path: FilePath, obj: object) -> None:
    with _atomic_output(file_path) as stream:
        pickle.dump(obj, stream, protocol=pickle.HIGHEST_PROTOCOL)


def load_object(file_path: FilePath) -> object:
    """Only load trusted, locally produced model files."""
    with Path(file_path).open("rb") as stream:
        return pickle.load(stream)


def evaluate_models(x_train, y_train, models: dict, params: dict, *, folds=5) -> dict:
    """Use the same stratified folds for every candidate. Never access holdout data."""
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=42)
    report = {}
    for name, estimator in models.items():
        search = GridSearchCV(
            estimator, params[name], scoring="f1_macro", cv=cv, error_score="raise", n_jobs=1
        )
        search.fit(x_train, y_train)
        models[name] = search.best_estimator_
        report[name] = {
            "cv_f1": float(search.best_score_),
            "cv_std": float(search.cv_results_["std_test_score"][search.best_index_]),
            "best_params": search.best_params_,
            "candidates": [
                {"params": p, "mean": float(mean), "std": float(std)}
                for p, mean, std in zip(
                    search.cv_results_["params"],
                    search.cv_results_["mean_test_score"],
                    search.cv_results_["std_test_score"],
                    strict=True,
                )
            ],
        }
    return report
