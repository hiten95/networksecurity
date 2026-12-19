from pymongo.errors import PyMongoError

from networksecurity.entity.config_entity import DataIngestionConfig, TrainingPipelineConfig
from networksecurity.mongodb import diagnostic, mongo_client


def main():
    try:
        with mongo_client() as client:
            client.admin.command("ping")
            print("MongoDB ping passed.")
            config = DataIngestionConfig(TrainingPipelineConfig())
            collection = client[config.database_name][config.collection_name]
            if collection.find_one({}, {"_id": 1}) is None:
                raise SystemExit(
                    "Collection is empty or missing. Check database and collection names."
                )
            print("Configured collection is readable and contains data.")
    except PyMongoError as exc:
        raise SystemExit(diagnostic(exc)) from None


if __name__ == "__main__":
    main()
