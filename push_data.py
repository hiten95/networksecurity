from networksecurity.components.schema import read_csv
from networksecurity.constant import training_pipeline as c
from networksecurity.entity.config_entity import DataIngestionConfig, TrainingPipelineConfig
from networksecurity.mongodb import load_settings, mongo_client


class NetworkDataExtract:
    def cv_to_json(self, file_path):
        return read_csv(file_path).to_dict(orient="records")

    def insert_data_mongodb(self, records, database, collection):
        with mongo_client() as client:
            target = client[database][collection]
            if target.find_one({}, {"_id": 1}) is not None:
                raise ValueError("Collection already contains data. Skipping upload.")
            result = target.insert_many(records)
            return len(result.inserted_ids)


if __name__ == "__main__":
    load_settings()
    config = DataIngestionConfig(TrainingPipelineConfig())
    extractor = NetworkDataExtract()
    records = extractor.cv_to_json(c.PROJECT_ROOT / "Network_Data" / c.FILE_NAME)
    count = extractor.insert_data_mongodb(records, config.database_name, config.collection_name)
    print(f"Inserted {count} records")
