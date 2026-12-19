from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class DataIngestionArtifact:
    train_file_path: Path
    test_file_path: Path


@dataclass(frozen=True, slots=True)
class DataValidationArtifact:
    validation_status: bool
    valid_train_file_path: Path
    valid_test_file_path: Path
    invalid_train_file_path: Path | None
    invalid_test_file_path: Path | None
    drift_report_file_path: Path


@dataclass(frozen=True, slots=True)
class DataTransformationArtifact:
    transformed_train_file_path: Path
    transformed_test_file_path: Path
    preprocessed_object_file_path: Path
    valid_train_file_path: Path
    valid_test_file_path: Path


@dataclass(frozen=True, slots=True)
class ClassificationMetricArtifact:
    f1_score: float
    precision_score: float
    recall_score: float


@dataclass(frozen=True, slots=True)
class ModelTrainerArtifact:
    trained_model_file_path: Path
    train_metric_artifact: ClassificationMetricArtifact
    test_metric_artifact: ClassificationMetricArtifact
