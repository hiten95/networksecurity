import os
from datetime import UTC, datetime
from pathlib import Path

from networksecurity.constant import training_pipeline as c


class TrainingPipelineConfig:
    def __init__(self, timestamp: datetime | None = None, *, root: Path = c.PROJECT_ROOT):
        self.timestamp = (timestamp or datetime.now(UTC)).strftime("%Y%m%d_%H%M%S_%f")
        self.pipeline_name = c.PIPELINE_NAME
        self.artifact_dir = Path(root) / c.ARTIFACT_DIR / self.timestamp
        self.artifact_s3_url = os.getenv("ARTIFACT_S3_URL")
        self.saved_model_s3_url = os.getenv("SAVED_MODEL_S3_URL")
        self.model_dir = Path(root) / c.SAVED_MODEL_DIR


class DataIngestionConfig:
    def __init__(self, training_pipeline_config: TrainingPipelineConfig):
        base = training_pipeline_config.artifact_dir / c.DATA_INGESTION_DIR_NAME
        self.database_name = os.getenv("MONGO_DB_DATABASE") or c.DATA_INGESTION_DATABASE_NAME
        self.collection_name = os.getenv("MONGO_DB_COLLECTION") or c.DATA_INGESTION_COLLECTION_NAME
        self.feature_store_dir = base / c.DATA_INGESTION_FEATURE_STORE_DIR
        self.feature_store_file_path = self.feature_store_dir / c.FILE_NAME
        self.ingested_dir = base / c.DATA_INGESTION_INGESTED_DIR
        self.train_test_split_ratio = c.DATA_INGESTION_TRAIN_TEST_SPLIT_RATIO
        self.train_file_path = self.ingested_dir / c.TRAIN_FILE_NAME
        self.test_file_path = self.ingested_dir / c.TEST_FILE_NAME


class DataValidationConfig:
    def __init__(self, training_pipeline_config: TrainingPipelineConfig):
        base = training_pipeline_config.artifact_dir / c.DATA_VALIDATION_DIR_NAME
        self.data_validation_dir = base
        self.validated_dir = base / c.DATA_VALIDATION_VALID_DIR
        self.invalid_dir = base / c.DATA_VALIDATION_INVALID_DIR
        self.valid_train_file_path = self.validated_dir / c.TRAIN_FILE_NAME
        self.valid_test_file_path = self.validated_dir / c.TEST_FILE_NAME
        self.invalid_train_file_path = self.invalid_dir / c.TRAIN_FILE_NAME
        self.invalid_test_file_path = self.invalid_dir / c.TEST_FILE_NAME
        self.drift_report_dir = base / c.DATA_VALIDATION_DRIFT_REPORT_DIR
        self.drift_report_file_path = (
            self.drift_report_dir / c.DATA_VALIDATION_DRIFT_REPORT_FILE_NAME
        )


class DataTransformationConfig:
    def __init__(self, training_pipeline_config: TrainingPipelineConfig):
        base = training_pipeline_config.artifact_dir / c.DATA_TRANSFORMATION_DIR_NAME
        self.data_transformation_dir = base
        self.transformed_train_dir = base / c.DATA_TRANSFORMATION_TRANSFORMED_TRAIN_DIR
        self.transformed_test_dir = base / c.DATA_TRANSFORMATION_TRANSFORMED_TEST_DIR
        self.transformed_train_file_path = (
            self.transformed_train_dir / c.TRAIN_FILE_NAME
        ).with_suffix(".npy")
        self.transformed_test_file_path = (
            self.transformed_test_dir / c.TEST_FILE_NAME
        ).with_suffix(".npy")
        self.preprocessed_object_file_path = (
            base / c.DATA_TRANSFORMATION_PREPROCESSED_OBJECT_FILE_NAME
        )


class ModelTrainerConfig:
    def __init__(self, training_pipeline_config: TrainingPipelineConfig):
        self.model_trainer_dir = training_pipeline_config.artifact_dir / c.MODEL_TRAINER_DIR
        self.trained_model_file_path = self.model_trainer_dir / c.MODEL_FILE_NAME
        self.model_dir = training_pipeline_config.model_dir
