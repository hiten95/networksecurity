import os
import sys

from networksecurity.exception.exception import NetworkSecurityException
from networksecurity.logging.logger import logging

from networksecurity.components.data_ingestion import DataIngestion
from networksecurity.components.data_validation import DataValidation
from networksecurity.components.data_transformation import DataTransformation
from networksecurity.components.model_trainer import ModelTrainer

from networksecurity.entity.config_entity import {
    TrainingPipelineConfig, 
    DataIngestionConfig, 
    DataValidationConfig, 
    DataTransformationConfig, 
    ModelTrainerConfig
}

from networksecurity.entity.artifact_entity import {
    DataIngestionArtifact, 
    DataValidationArtifact, 
    DataTransformationArtifact, 
    ModelTrainerArtifact
}


class TrainingPipeline:
    def __init__(self, training_pipeline_config):
        try:
            self.training_pipeline_config = TrainingPipelineConfig()
            self.s3_sync = S3Sync()


    def start_data_ingestion(self):
        try:
            # Data Ingestion
            data_ingestion_config = DataIngestionConfig(self.training_pipeline_config)
            logging.info("Initiating data ingestion")
            data_ingestion = DataIngestion(data_ingestion_config)
            data_ingestion_artifact = data_ingestion.initiate_data_ingestion()
            logging.info("Data ingestion completed")
            return data_ingestion_artifact
        except Exception as e:
            raise NetworkSecurityException(e, sys) from e
    def start_data_validation(self, data_ingestion_artifact):
        try:
            # Data Validation
            data_validation_config = DataValidationConfig(self.training_pipeline_config)
            data_validation = DataValidation(data_ingestion_artifact, data_validation_config)
            data_validation_artifact = data_validation.initiate_data_validation()
            logging.info("Data validation completed")
            return data_validation_artifact
        except Exception as e:
            raise NetworkSecurityException(e, sys) from e

    def start_data_transformation(self, data_validation_artifact):
        try:
            # Data Transformation
            data_transformation_config = DataTransformationConfig(self.training_pipeline_config)
            data_transformation = DataTransformation(data_validation_artifact, data_transformation_config)
            data_transformation_artifact = data_transformation.initiate_data_transformation()
            logging.info("Data transformation completed")
            return data_transformation_artifact
        except Exception as e:
            raise NetworkSecurityException(e, sys) from e

    def start_model_trainer(self, data_transformation_artifact):
        try:
            # Model Trainer
            model_trainer_config = ModelTrainerConfig(self.training_pipeline_config)
            model_trainer = ModelTrainer(model_trainer_config, data_transformation_artifact)
            model_report = model_trainer.train_model(
                x_train=data_transformation_artifact.transformed_train_file_path,
                y_train=data_transformation_artifact.transformed_test_file_path,
                x_test=data_transformation_artifact.transformed_train_file_path,
                y_test=data_transformation_artifact.transformed_test_file_path
            )
            return model_report
        except Exception as e:
            raise NetworkSecurityException(e, sys) from e
# local to s3
    def sync_artifacts_dir_to_s3(self):
        try:
            aws_bucket_url = f"s3://{self.training_pipeline_config.artifact_bucket_name}/{self.training_pipeline_config.artifact_bucket_key}"
            self.s3_sync.sync_folder_to_s3(folder=self.training_pipeline_config.artifact_dir, aws_bucket_url=aws_bucket_url)
        except Exception as e:
            raise NetworkSecurityException(e, sys) from e
# local to s3 final model 
    def sync_saved_model_dir_to_s3(self):
        try:
            aws_bucket_url = f"s3://{self.training_pipeline_config.saved_model_bucket_name}/{self.training_pipeline_config.saved_model_bucket_key}"
            self.s3_sync.sync_folder_to_s3(folder=self.training_pipeline_config.saved_model_dir, aws_bucket_url=aws_bucket_url)
        except Exception as e:
            raise NetworkSecurityException(e, sys) from e

        

    def run_pipeline(self):
        try:
            data_ingestion_artifact = self.start_data_ingestion()
            data_validation_artifact = self.start_data_validation(data_ingestion_artifact)
            data_transformation_artifact = self.start_data_transformation(data_validation_artifact)
            model_report = self.start_model_trainer(data_transformation_artifact)
            logging.info(f"Model training completed. Model report: {model_report}")
            return model_report
        except Exception as e:
            raise NetworkSecurityException(e, sys) from e