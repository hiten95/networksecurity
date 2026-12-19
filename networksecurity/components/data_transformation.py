import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from networksecurity.components.schema import read_csv
from networksecurity.constant.training_pipeline import (
    DATA_TRANSFORMATION_IMPUTER_PARAMS,
    TARGET_COLUMN,
)
from networksecurity.entity.artifact_entity import DataTransformationArtifact
from networksecurity.utils.main_utils.utils import save_numpy_array_data, save_object


class DataTransformation:
    def __init__(self, data_validation_artifact, data_transformation_config):
        self.data_validation_artifact = data_validation_artifact
        self.data_transformation_config = data_transformation_config

    def get_data_transformer_object(self):
        return Pipeline([("imputer", SimpleImputer(**DATA_TRANSFORMATION_IMPUTER_PARAMS))])

    def initiate_data_transformation(self):
        valid = self.data_validation_artifact
        cfg = self.data_transformation_config
        if not valid.validation_status:
            raise ValueError(f"Validation failed. Review {valid.drift_report_file_path}")
        train = read_csv(valid.valid_train_file_path)
        test = read_csv(valid.valid_test_file_path)
        y_train, y_test = train.pop(TARGET_COLUMN), test.pop(TARGET_COLUMN)
        processor = self.get_data_transformer_object()
        x_train = processor.fit_transform(train)
        x_test = processor.transform(test)
        for values, labels, path in (
            (x_train, y_train, cfg.transformed_train_file_path),
            (x_test, y_test, cfg.transformed_test_file_path),
        ):
            if values.shape[1] != train.shape[1] or not np.isfinite(values).all():
                raise ValueError("Invalid transformed features")
            save_numpy_array_data(path, np.column_stack((values, labels)))
        save_object(cfg.preprocessed_object_file_path, processor)
        return DataTransformationArtifact(
            cfg.transformed_train_file_path,
            cfg.transformed_test_file_path,
            cfg.preprocessed_object_file_path,
            valid.valid_train_file_path,
            valid.valid_test_file_path,
        )
