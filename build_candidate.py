"""Build and evaluate an isolated release candidate from the versioned dataset."""

from uuid import uuid4

from networksecurity.components.data_ingestion import DataIngestion
from networksecurity.components.schema import read_csv
from networksecurity.constant import training_pipeline as c
from networksecurity.dashboard import fingerprints
from networksecurity.entity.artifact_entity import DataIngestionArtifact
from networksecurity.entity.config_entity import DataIngestionConfig, TrainingPipelineConfig
from networksecurity.pipeline.training_pipeline import TrainingPipeline
from networksecurity.utils.main_utils.utils import read_yaml_file, write_yaml_file


def check_quality(report):
    if not (
        report["test"]["f1_score"] >= 0.95
        and report["classification"]["-1"]["recall"] >= 0.94
        and report["test_rows"] >= 1000
    ):
        raise ValueError("Candidate failed F1, phishing recall or holdout size gate")


def build():
    candidate = uuid4().hex[:12]
    root = c.PROJECT_ROOT / "candidates" / candidate
    run = TrainingPipelineConfig(root=root)
    config = DataIngestionConfig(run)
    ingest = DataIngestion(config)
    ingest.split_data_as_train_test(read_csv(c.PROJECT_ROOT / "Network_Data" / c.FILE_NAME))
    pipe = TrainingPipeline(run)
    raw = DataIngestionArtifact(config.train_file_path, config.test_file_path)
    valid = pipe.start_data_validation(raw)
    trained = pipe.start_model_trainer(pipe.start_data_transformation(valid))
    report = read_yaml_file(trained.trained_model_file_path.parent / "evaluation.yaml")
    check_quality(report)
    manifest = run.model_dir / "dashboard.yaml"
    metadata = read_yaml_file(manifest)
    if metadata["files"] != fingerprints(run.model_dir):
        raise ValueError("Candidate files do not match report")
    metadata["version"] = candidate
    write_yaml_file(manifest, metadata)
    print(
        f"Passed: {candidate}, macro F1 {report['test']['f1_score']:.4f}, "
        f"phishing recall {report['classification']['-1']['recall']:.4f}"
    )
    return run.model_dir


if __name__ == "__main__":
    print(build())
