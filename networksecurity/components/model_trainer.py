from dataclasses import asdict

import pandas as pd
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from networksecurity.components.schema import read_csv
from networksecurity.constant.training_pipeline import (
    DATA_TRANSFORMATION_IMPUTER_PARAMS,
    MODEL_FILE_NAME,
    PREPROCESSOR_FILE_NAME,
    TARGET_COLUMN,
)
from networksecurity.dashboard import publish_metadata
from networksecurity.entity.artifact_entity import ModelTrainerArtifact
from networksecurity.utils.main_utils.utils import evaluate_models, save_object, write_yaml_file
from networksecurity.utils.ml_utils.metric.classification_metric import get_classification_score


def candidates():
    estimators = {
        "RandomForest": (
            RandomForestClassifier(n_estimators=120, random_state=42, n_jobs=2),
            {"max_features": ["sqrt", 0.5], "min_samples_leaf": [1, 3]},
        ),
        "DecisionTree": (
            DecisionTreeClassifier(random_state=42),
            {"max_depth": [8, None], "min_samples_leaf": [1, 5]},
        ),
        "GradientBoosting": (
            GradientBoostingClassifier(random_state=42),
            {"n_estimators": [80, 150], "max_depth": [2, 3]},
        ),
        "LogisticRegression": (LogisticRegression(max_iter=1000), {"alpha": [10.0, 1.0, 0.1]}),
        "AdaBoost": (
            AdaBoostClassifier(random_state=42),
            {"n_estimators": [50, 100], "learning_rate": [0.5, 1.0]},
        ),
    }
    models, grids = {}, {}
    for name, (model, grid) in estimators.items():
        models[name] = Pipeline(
            [
                ("imputer", SimpleImputer(**DATA_TRANSFORMATION_IMPUTER_PARAMS)),
                ("classifier", model),
            ]
        )
        grids[name] = {f"classifier__{k}": v for k, v in grid.items()}
    return models, grids


class ModelTrainer:
    def __init__(self, model_trainer_config, data_transformation_artifact):
        self.config = model_trainer_config
        self.data = data_transformation_artifact

    def initiate_model_trainer(self):
        # Use pre-imputation data so each fold learns its own fill values.
        train = read_csv(self.data.valid_train_file_path)
        test = read_csv(self.data.valid_test_file_path)
        y_train, y_test = train.pop(TARGET_COLUMN), test.pop(TARGET_COLUMN)
        if not train.merge(test, how="inner", on=list(train.columns)).empty:
            raise ValueError("Training and holdout data overlap")
        if y_train.value_counts().min() < 5 or y_train.nunique() != 2 or y_test.nunique() != 2:
            raise ValueError("Need both classes and five training rows per class")
        models, grids = candidates()
        scores = evaluate_models(train, y_train, models, grids)
        name = max(scores, key=lambda key: scores[key]["cv_f1"])
        pipeline = models[name]
        predicted = pipeline.predict(test)
        train_metrics = get_classification_score(y_train, pipeline.predict(train))
        test_metrics = get_classification_score(y_test, predicted)
        report = {
            "winner": name,
            "scoring": "macro F1",
            "folds": 5,
            "seed": 42,
            "train_rows": len(train),
            "test_rows": len(test),
            "models": scores,
            "train": asdict(train_metrics),
            "test": asdict(test_metrics),
            "accuracy": float(accuracy_score(y_test, predicted)),
            "labels": [-1, 1],
            "confusion_matrix": confusion_matrix(y_test, predicted, labels=[-1, 1]).tolist(),
            "classification": classification_report(
                y_test, predicted, output_dict=True, zero_division=0
            ),
        }
        config = self.config
        out = config.model_trainer_dir
        write_yaml_file(out / "evaluation.yaml", report)
        save_object(config.trained_model_file_path, pipeline)
        importance = permutation_importance(
            pipeline, test, y_test, n_repeats=5, scoring="f1_macro", random_state=42
        )
        pd.DataFrame(
            {
                "feature": test.columns,
                "mean_drop": importance.importances_mean,
                "std": importance.importances_std,
            }
        ).sort_values("mean_drop", ascending=False).to_csv(out / "importance.csv", index=False)
        from networksecurity.components.tracking import record_run

        record_run(config, pipeline, report, self.data)
        save_object(config.model_dir / PREPROCESSOR_FILE_NAME, pipeline[:-1])
        save_object(config.model_dir / MODEL_FILE_NAME, pipeline[-1])
        publish_metadata(config.model_dir, out)
        return ModelTrainerArtifact(config.trained_model_file_path, train_metrics, test_metrics)
