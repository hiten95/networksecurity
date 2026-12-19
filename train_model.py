"""Train a new version from a completed Phase 2 run without contacting MongoDB."""

import argparse
from pathlib import Path

from networksecurity.components.model_trainer import ModelTrainer
from networksecurity.entity.artifact_entity import DataTransformationArtifact
from networksecurity.entity.config_entity import (
    DataTransformationConfig,
    DataValidationConfig,
    ModelTrainerConfig,
    TrainingPipelineConfig,
)
from networksecurity.utils.main_utils.utils import read_yaml_file


def train_from_run(source: Path):
    run = TrainingPipelineConfig()
    run.artifact_dir = source.resolve()
    valid = DataValidationConfig(run)
    transformed = DataTransformationConfig(run)
    report = read_yaml_file(valid.drift_report_file_path)
    if not report or any(row["drift_status"] for row in report.values()):
        raise ValueError("Phase 2 drift check did not pass")
    data = DataTransformationArtifact(
        transformed.transformed_train_file_path,
        transformed.transformed_test_file_path,
        transformed.preprocessed_object_file_path,
        valid.valid_train_file_path,
        valid.valid_test_file_path,
    )
    return ModelTrainer(ModelTrainerConfig(TrainingPipelineConfig()), data).initiate_model_trainer()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    print(train_from_run(parser.parse_args().source))
