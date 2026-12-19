from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

import push_data
from networksecurity.components.data_ingestion import DataIngestion
from networksecurity.components.data_transformation import DataTransformation
from networksecurity.components.data_validation import DataValidation
from networksecurity.components.schema import normalize
from networksecurity.constant import training_pipeline as c
from networksecurity.entity import config_entity as cfg
from networksecurity.entity.artifact_entity import DataValidationArtifact
from networksecurity.utils.main_utils.utils import load_object


@pytest.fixture
def data():
    return pd.read_csv(c.PROJECT_ROOT / "Network_Data" / c.FILE_NAME, nrows=100)


def test_clean_split(tmp_path, data):
    run = cfg.TrainingPipelineConfig(root=tmp_path)
    ingest = DataIngestion(cfg.DataIngestionConfig(run))
    conflict = data.iloc[[0]].copy()
    conflict["Result"] *= -1
    source = pd.concat([data, conflict, data.iloc[[1]]])
    train, test = ingest.split_data_as_train_test(source)
    assert len(train) + len(test) == 99
    keys = list(data.columns[:-1])
    assert train.merge(test, on=keys).empty
    assert pd.concat([train, test]).merge(conflict, on=keys).empty
    shuffled = source.sample(frac=1, random_state=7)
    other, _ = ingest.split_data_as_train_test(shuffled)
    pd.testing.assert_frame_equal(train, other)


def test_schema(data):
    for bad in (
        data.iloc[:0],
        data.assign(Result=0),
        data.assign(port=5),
        data.drop(columns="port"),
    ):
        with pytest.raises(ValueError):
            normalize(bad)


def test_drift_stops_transform(tmp_path):
    run = cfg.TrainingPipelineConfig(root=tmp_path)
    config = cfg.DataValidationConfig(run)
    check = DataValidation(None, config)
    assert not check.detect_dataset_drift(
        pd.DataFrame({"a": [1] * 100}), pd.DataFrame({"a": [-1] * 100})
    )
    failed = DataValidationArtifact(
        False,
        config.valid_train_file_path,
        config.valid_test_file_path,
        None,
        None,
        config.drift_report_file_path,
    )
    with pytest.raises(ValueError, match="Validation failed"):
        DataTransformation(failed, cfg.DataTransformationConfig(run)).initiate_data_transformation()


def test_train_only_imputation(tmp_path, data):
    run = cfg.TrainingPipelineConfig(root=tmp_path)
    train = tmp_path / "train.csv"
    test = tmp_path / "test.csv"
    data.iloc[:10].assign(port=[1] * 5 + [-1] * 4 + [np.nan]).to_csv(train, index=False)
    data.iloc[10:].assign(port=[np.nan] + [-1] * 89).to_csv(test, index=False)
    valid = DataValidationArtifact(True, train, test, None, None, tmp_path / "report.yaml")
    result = DataTransformation(
        valid, cfg.DataTransformationConfig(run)
    ).initiate_data_transformation()
    processor = load_object(result.preprocessed_object_file_path)
    assert "Result" not in processor.feature_names_in_
    assert np.load(result.transformed_test_file_path)[0, data.columns.get_loc("port")] == 1


def test_upload_guard(monkeypatch):
    client = MagicMock()
    collection = client.__enter__.return_value["db"]["data"]
    monkeypatch.setattr(push_data, "mongo_client", lambda: client)
    with pytest.raises(ValueError, match="already contains"):
        push_data.NetworkDataExtract().insert_data_mongodb([{}], "db", "data")
    collection.insert_many.assert_not_called()
