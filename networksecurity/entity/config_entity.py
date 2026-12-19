from datetime import datetime
import os

form networksecurity.constant.training_pipeline import ARTIFACT_DIR

print(f"Current working directory: {os.getcwd()}")
current_time_stamp = f"{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}"
ARTIFACT_DIR = os.path.join(ARTIFACT_DIR, current_time_stamp)
class TrainingPipelineConfig:
    def __init__(self,timestamp = datetime.now():
        timestamp = timestamp.strftime("%Y-%m-%d_%H-%M-%S")
        self.pipeline_name = training_pipeline.PIPELINE_NAME
        self.artifact_dir = os.path.join(self.artifact_name,timestamp)
        self.model_dir = os.path.join("final_model")
        self.timestamp = timestamp

class DataIngestionConfig:
    def __init__(self, 
                 database_name: str,
                 collection_name: str,
                 feature_store_dir: str,
                 ingested_dir: str):
        self.database_name = database_name
        self.collection_name = collection_name
        self.feature_store_dir = os.path.join(ARTIFACT_DIR, feature_store_dir)
        self.ingested_dir = os.path.join(ARTIFACT_DIR, ingested_dir)
        self.train_test_split_ratio = 0.2
        self.train_file_path = os.path.join(self.ingested_dir, "train.csv")
        self.test_file_path = os.path.join(self.ingested_dir, "test.csv")
        
class ConfigEntity:
    def __init__(self, 
                 data_ingestion_config: dict,
                 data_validation_config: dict,
                 data_transformation_config: dict,
                 model_trainer_config: dict,
                 model_evaluation_config: dict,
                 model_pusher_config: dict):
        self.data_ingestion_config = data_ingestion_config
        self.data_validation_config = data_validation_config
        self.data_transformation_config = data_transformation_config
        self.model_trainer_config = model_trainer_config
        self.model_evaluation_config = model_evaluation_config
        self.model_pusher_config = model_pusher_config

class DataValidationConfig:
    def __init__(self,training_pipeline_config: TrainingPipelineConfig):
        self.data_validation_dir = os.path.join(training_pipeline_config.artifact_dir, "data_validation")
        self.validated_dir = os.path.join(self.data_validation_dir, "validated")
        self.invalid_dir = os.path.join(self.data_validation_dir, "invalid")
        self.drift_report_dir = os.path.join(self.data_validation_dir, "drift_report")
        self.drift_report_file_path = os.path.join(self.drift_report_dir, "report.yaml")
        self.drift_report_file_path = os.path.join(
            self.drift_report_dir,
            training_pipeline.DATA_VALIDATION_DRIFT_REPORT_DIR,
            training_pipeline.DATA_VALIDATION_DRIFT_REPORT_FILE_NAME,
        )
        
class DataTransformationConfig:
    def __init__(self,training_pipeline_config: TrainingPipelineConfig):
        self.data_transformation_dir = os.path.join(training_pipeline_config.artifact_dir, "data_transformation")
        self.transformed_train_dir = os.path.join(self.data_transformation_dir, "transformed_train")
        self.transformed_train_file_path = os.path.join(self.transformed_train_dir, training_pipeline.TRAIN_FILE_NAME.replace(".csv", ".npy"))
        self.transformed_test_dir = os.path.join(self.data_transformation_dir, "transformed_test",training_pipeline.TEST_FILE_NAME.replace(".csv", ".npy"))
        self.preprocessed_object_file_path = os.path.join(self.data_transformation_dir, "preprocessed_object.pkl",training_pipeline.PREPROCESSED_OBJECT_FILE_NAME)


class ModelTrainerConfig:
    def __init__(self, training_pipeline_config: TrainingPipelineConfig): 
        self.model_trainer_dir:str= os.path.join(training_pipeline_config.artifact_dir, "model_trainer") 
        self.model_trainer_dir:str = os.path.join(training_pipeline_config.artifact_dir, "model_trainer")
        self.model_file_path = os.path.join(self.model_trainer_dir, training_pipeline.MODEL_FILE_NAME)
        self.expected_accuracy = training_pipeline.MODEL_EXPECTED_SCORE
        self.overfitting_underfitting_threshold = training_pipeline.MODEL_OVERFITTING_UNDERFITTING_THRESHOLD 

        


