from networksecurity.components.data_ingestion import DataIngestion
from networksecurity.exception.exception import NetworkSecurityException
from networksecurity.logging.logger import logging
from networksecurity.entity.config_entity import DataIngestionConfig, DataValidationConfig
from networksecurity.entity.config_entity import TrainingPipelineConfig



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
        
    except Exception as e:
        raise NetworkSecurityException(e, sys) from e
        