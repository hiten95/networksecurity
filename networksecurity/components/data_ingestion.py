import pandas as pd
from sklearn.model_selection import train_test_split

from networksecurity.components.schema import normalize
from networksecurity.constant.training_pipeline import TARGET_COLUMN
from networksecurity.entity.artifact_entity import DataIngestionArtifact
from networksecurity.entity.config_entity import DataIngestionConfig
from networksecurity.logging.logger import logger
from networksecurity.mongodb import load_settings, mongo_client
from networksecurity.utils.main_utils.utils import write_yaml_file

load_settings()


class DataIngestion:
    def __init__(self, data_ingestion_config: DataIngestionConfig):
        self.data_ingestion_config = data_ingestion_config

    def export_collection_as_dataframe(self):
        cfg = self.data_ingestion_config
        with mongo_client() as client:
            collection = client[cfg.database_name][cfg.collection_name]
            return pd.DataFrame.from_records(list(collection.find({}, {"_id": 0})))

    def export_data_into_feature_store(self, dataframe):
        path = self.data_ingestion_config.feature_store_file_path
        path.parent.mkdir(parents=True, exist_ok=True)
        dataframe.to_csv(path, index=False)
        return dataframe

    def split_data_as_train_test(self, dataframe):
        cfg = self.data_ingestion_config
        unique = normalize(dataframe).drop_duplicates()
        features = unique.columns.drop(TARGET_COLUMN).tolist()
        conflicts = unique.duplicated(subset=features, keep=False)
        clean = unique.loc[~conflicts].sort_values(features).reset_index(drop=True)
        cfg.ingested_dir.mkdir(parents=True, exist_ok=True)
        unique.loc[conflicts].to_csv(cfg.ingested_dir / "conflicting_labels.csv", index=False)
        counts = clean[TARGET_COLUMN].value_counts()
        if len(counts) != 2 or counts.min() < 2:
            raise ValueError("Need at least two unambiguous examples per class")
        train, test = train_test_split(
            clean,
            stratify=clean[TARGET_COLUMN],
            test_size=cfg.train_test_split_ratio,
            random_state=42,
        )
        if any(part[TARGET_COLUMN].nunique() != 2 for part in (train, test)):
            raise ValueError("Too few examples for both classes in each split")
        train.to_csv(cfg.train_file_path, index=False)
        test.to_csv(cfg.test_file_path, index=False)
        summary = {
            "source_rows": len(dataframe),
            "exact_duplicates": len(dataframe) - len(unique),
            "conflicting_unique_rows": int(conflicts.sum()),
            "train_rows": len(train),
            "test_rows": len(test),
            "train_labels": train[TARGET_COLUMN].value_counts().to_dict(),
            "test_labels": test[TARGET_COLUMN].value_counts().to_dict(),
        }
        write_yaml_file(cfg.ingested_dir / "summary.yaml", summary)
        logger.info("Ingestion summary %s", summary)
        return train, test

    def initiate_data_ingestion(self):
        cfg = self.data_ingestion_config
        data = self.export_collection_as_dataframe()
        self.export_data_into_feature_store(data)
        self.split_data_as_train_test(data)
        return DataIngestionArtifact(cfg.train_file_path, cfg.test_file_path)
