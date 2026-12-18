import os
import sys
from numpy as np
import pandas as pd
"""
defining the constant variables for the project
"""

TARGET_COLUMN = "Result"
PIPELINE_NAME: str = "NetworkSecurity"
ARTIFACT_DIR: str = "Artifacts"
FILE_NAME: str = "phisingData.csv"

TRAIN_FILE_NAME: str = "train.csv"
TEST_FILE_NAME: str = "test.csv"

SCHEMA_FILE_NAME = os.path.join("date_schema", "schema.yaml")

SAVED_MODEL_DIR = os.path.join("saved_models")

MODEL_FILE_NAME = "model.pkl"



"""
Data Ingestion related contant start with DATA_INGESTION VAR NAME

"""
DATA_INGESTION_COLLECTION_NAME = "NetworkData"
DATA_INGESTION_DATABASE_NAME = "HITENAI"
DATA_INGESTION_DIR_NAME = "data_ingestion"
DATA_INGESTION_FEATURE_STORE_DIR = "feature_store"
DATA_INGESTION_INGESTED_DIR = "ingested"
DATA_INGESTION_TRAIN_TEST_SPLIT_RATION = 0.2 
 


"""
Data Validation related contant start with DATA_VALIDATION VAR NAME

"""
DATA_VALIDATION_DIR_NAME = "data_validation"
DATA_VALIDATION_VALID_DIR = "validated"
DATA_VALIDATION_INVALID_DIR = "invalid"
DATA_VALIDATION_DRIFT_REPORT_DIR = "drift_report"
DATA_VALIDATION_DRIFT_REPORT_FILE_NAME = "report.yaml"

"""
Data Transformation related contant start with DATA_TRANSFORMATION VAR NAME

"""
DATA_TRANSFORMATION_DIR_NAME = "data_transformation"
DATA_TRANSFORMATION_TRANSFORMED_TRAIN_DIR = "transformed_train"
DATA_TRANSFORMATION_TRANSFORMED_TEST_DIR = "transformed_test"
DATA_TRANSFORMATION_PREPROCESSED_OBJECT_FILE_NAME = "preprocessed_object.pkl"


### knn inputer class to remove nan values  
DATA_TRANSFORMATION_IMPUTER_PARAMS: dict = {
    "missing_values": np.nan,
    "n_neighbors": 3,
    "weights": "uniform",
}

