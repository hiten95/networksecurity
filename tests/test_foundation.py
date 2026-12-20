import logging
from dataclasses import FrozenInstanceError
from datetime import datetime

import numpy as np
import pandas as pd
import pytest
from sklearn.tree import DecisionTreeClassifier

from networksecurity.components import model_trainer
from networksecurity.components.data_ingestion import DataIngestion
from networksecurity.components.data_transformation import DataTransformation
from networksecurity.components.data_validation import DataValidation
from networksecurity.constant import training_pipeline as c
from networksecurity.entity import config_entity as cfg
from networksecurity.exception.exception import NetworkSecurityException
from networksecurity.logging.logger import configure_logger
from networksecurity.utils.main_utils import utils


def test_config(tmp_path, monkeypatch):
    monkeypatch.setenv("MONGO_DB_DATABASE", "sample")
    run = cfg.TrainingPipelineConfig(datetime(2025, 1, 1), root=tmp_path)
    assert cfg.DataIngestionConfig(run).database_name == "sample"
    assert cfg.ModelTrainerConfig(run).trained_model_file_path.is_relative_to(run.artifact_dir)
    assert not run.artifact_dir.exists()


def test_artifact_handoff(tmp_path, monkeypatch):
    run = cfg.TrainingPipelineConfig(root=tmp_path)
    ingestion = DataIngestion(cfg.DataIngestionConfig(run))
    data = pd.read_csv(c.PROJECT_ROOT / "Network_Data" / c.FILE_NAME, nrows=100)
    monkeypatch.setattr(ingestion, "export_collection_as_dataframe", lambda: data)
    raw = ingestion.initiate_data_ingestion()
    with pytest.raises(FrozenInstanceError):
        raw.train_file_path = None
    valid = DataValidation(raw, cfg.DataValidationConfig(run)).initiate_data_validation()
    assert utils.read_yaml_file(valid.drift_report_file_path).keys() == set(data.columns)
    result = DataTransformation(
        valid, cfg.DataTransformationConfig(run)
    ).initiate_data_transformation()
    assert utils.load_numpy_array_data(result.transformed_train_file_path).shape == (80, 31)
    assert utils.load_numpy_array_data(result.transformed_test_file_path).shape == (20, 31)
    assert utils.load_object(result.preprocessed_object_file_path).n_features_in_ == 30
    assert not run.model_dir.exists()

    original = model_trainer.candidates

    def small_grid():
        models, grids = original()
        return {"DecisionTree": models["DecisionTree"]}, {"DecisionTree": {}}

    monkeypatch.setattr(model_trainer, "candidates", small_grid)
    trainer = model_trainer.ModelTrainer(cfg.ModelTrainerConfig(run), result)
    artifact = trainer.initiate_model_trainer()
    predictor = utils.load_object(artifact.trained_model_file_path)
    assert predictor.predict(data.drop(columns=[c.TARGET_COLUMN])).shape == (100,)
    assert (run.model_dir / c.MODEL_FILE_NAME).is_file()
    out = artifact.trained_model_file_path.parent
    version = utils.read_yaml_file(out / "version.yaml")
    assert version["version"] == "1"
    chart = (out / "performance.png").read_bytes()
    assert chart.startswith(b"\x89PNG\r\n\x1a\n")
    logged = tmp_path / ".mlflow" / "artifacts" / version["run_id"] / "artifacts"
    assert (logged / "performance.png").read_bytes() == chart
    scores = utils.read_yaml_file(out / "evaluation.yaml")
    assert scores["winner"] == "DecisionTree"
    assert np.sum(scores["confusion_matrix"]) == 20
    assert len(pd.read_csv(out / "importance.csv")) == 30


def test_serialization(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    utils.write_yaml_file("sample.yaml", {"key": "✓"})
    assert utils.read_yaml_file("sample.yaml") == {"key": "✓"}
    utils.save_numpy_array_data("file.npy", np.arange(3))
    with pytest.raises(ValueError):
        utils.save_numpy_array_data("file.npy", np.array([object()]))
    np.testing.assert_array_equal(np.load("file.npy"), np.arange(3))


def test_error_context():
    assert str(NetworkSecurityException("oops")) == "oops"
    try:
        raise ValueError("mongodb://user:secret@host")
    except ValueError as exc:
        error = NetworkSecurityException(exc)
    assert error.filename == __file__
    assert error.lineno and "secret" not in str(error)
    assert str(NetworkSecurityException(error)) == str(error)


def test_logging(tmp_path):
    root_handlers = logging.getLogger().handlers.copy()
    log = configure_logger(tmp_path, name="phase1-test")
    try:
        assert configure_logger(tmp_path, name=log.name) is log
        log.info("test %s", "mongodb+srv://user:secret@example.com")
        text = (tmp_path / "pipeline.log").read_text()
        assert text.count("redacted") == 1 and "secret" not in text
        assert logging.getLogger().handlers == root_handlers
    finally:
        for handler in log.handlers[:]:
            handler.close()
            log.removeHandler(handler)


def test_model_evaluation():
    x = np.array([[0], [1]] * 6)
    y = x.ravel()
    models = {"tree": DecisionTreeClassifier(random_state=42)}
    report = utils.evaluate_models(x, y, models, {"tree": {"max_depth": [1]}})
    assert report["tree"]["cv_f1"] == 1
    assert "test_model_score" not in report["tree"]
    np.testing.assert_array_equal(models["tree"].predict(x), y)
