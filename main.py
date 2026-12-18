from networksecurity.components.data_ingestion import DataIngestion
from networksecurity.exception.exception import NetworkSecurityException
from networksecurity.logging.logger import logging
from networksecurity.entity.config_entity import DataIngestionConfig, DataValidationConfig, DataTransformationConfig
from networksecurity.entity.config_entity import TrainingPipelineConfig

from networksecurity.components.data_transformation import DataTransformation

if __name__ == "__main__":
    try:
        training_pipeline_config = TrainingPipelineConfig()
        data_ingestion_config = DataIngestionConfig(training_pipeline_config)

        data_ingestion = DataIngestion(data_ingestion_config)
        logging.info("Initiate the data ingestion")
        dataingestion_artifact = data_ingestion.initiate_data_ingestion()
        logging.info("Data ingestion completed")
        data_validation_config = DataValidationConfig(training_pipeline_config)
        Data_validation_config = DataValidationConfig(data_ingestion_config,data_validation_config)
        logging.info("Initiate the data validation")
        data_validation_artifact = DataValidation.initiate_data_validation(dataingestion_artifact, data_validation_config)
        logging.info("Data validation completed")
        
        print(dataingestion_artifact)
        print(data_validation_artifact)
        data_transformation_config = DataTransformationConfig(training_pipeline_config)
        data_transformation = DataTransformation(data_validation_artifact, data_transformation_config)
        logging.info("Initiate the data transformation")
        data_transformation_artifact = data_transformation.initiate_data_transformation()
        logging.info("Data transformation completed")
        print(data_transformation_artifact)
        


        logging.info("All components executed successfully")    
        model_trainer_config = ModelTrainerConfig(training_pipeline_config)
        model_trainer = ModelTrainer(model_trainer_config, data_transformation_artifact)
        model_report = model_trainer.train_model(x_train=data_transformation_artifact.transformed_train_file_path, y_train=data_transformation_artifact.transformed_test_file_path, x_test=data_transformation_artifact.transformed_train_file_path, y_test=data_transformation_artifact.transformed_test_file_path)

        logging.info(f"Model training completed. Model report: {model_report}")
        
    except Exception as e:
        raise NetworkSecurityException(e, sys) from e
        