import pandas as pd
from scipy.stats import chi2_contingency, fisher_exact

from networksecurity.components.schema import read_csv, schema_columns
from networksecurity.constant.training_pipeline import TARGET_COLUMN
from networksecurity.entity.artifact_entity import DataValidationArtifact
from networksecurity.utils.main_utils.utils import write_yaml_file


class DataValidation:
    def __init__(self, data_ingestion_artifact, data_validation_config):
        self.data_ingestion_artifact = data_ingestion_artifact
        self.data_validation_config = data_validation_config

    def validate_number_of_columns(self, dataframe):
        return dataframe.columns.is_unique and set(dataframe.columns) == set(schema_columns())

    def detect_dataset_drift(self, base_df, current_df, threshold=0.05):
        """Compare categorical frequencies, including missingness, with Bonferroni correction."""
        report = {}
        for name in base_df:
            table = (
                pd.concat(
                    [frame[name].fillna(99).value_counts() for frame in (base_df, current_df)],
                    axis=1,
                )
                .fillna(0)
                .astype(int)
                .to_numpy()
                .T
            )
            if table.shape[1] == 1:
                method, p = "constant", 1.0
            elif table.shape[1] == 2:
                method, p = "fisher", fisher_exact(table).pvalue
            else:
                method, p = "chi_square", chi2_contingency(table).pvalue
            adjusted = min(1.0, float(p) * len(base_df.columns))
            report[name] = {
                "method": method,
                "p_value": float(p),
                "adjusted_p": adjusted,
                "drift_status": adjusted < threshold,
            }
        write_yaml_file(self.data_validation_config.drift_report_file_path, report)
        return not any(item["drift_status"] for item in report.values())

    def initiate_data_validation(self):
        raw = self.data_ingestion_artifact
        cfg = self.data_validation_config
        train, test = read_csv(raw.train_file_path), read_csv(raw.test_file_path)
        features = train.columns.drop(TARGET_COLUMN).tolist()
        if train[features].isna().all().any():
            raise ValueError("Training data contains an entirely missing feature")
        if pd.concat([train, test]).duplicated(subset=features).any():
            raise ValueError("Duplicate feature vectors within or across splits")
        if any(part[TARGET_COLUMN].nunique() != 2 for part in (train, test)):
            raise ValueError("Both splits must contain both classes")
        passed = self.detect_dataset_drift(train, test)
        paths = (
            (cfg.valid_train_file_path, cfg.valid_test_file_path)
            if passed
            else (cfg.invalid_train_file_path, cfg.invalid_test_file_path)
        )
        paths[0].parent.mkdir(parents=True, exist_ok=True)
        train.to_csv(paths[0], index=False)
        test.to_csv(paths[1], index=False)
        return DataValidationArtifact(
            validation_status=passed,
            valid_train_file_path=cfg.valid_train_file_path,
            valid_test_file_path=cfg.valid_test_file_path,
            invalid_train_file_path=None if passed else paths[0],
            invalid_test_file_path=None if passed else paths[1],
            drift_report_file_path=cfg.drift_report_file_path,
        )
