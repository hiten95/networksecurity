import os
import sys

from networksecurity.exception.exception import NetworkSecurityException
from networksecurity.logging.logger import logging

from networksecurity.utils.ml_utils.model.estimator import NetworkModel

from networksecurity.utils.main_utils.utils import save_object, load_object

from networksecurity.utils.main_utils.utils import load_numpy_array_data

from networksecurity.utils.ml_utils.metric.classification_metric import get_classification_score


import mlflow

import dagshub

dagshub.init(repo_name="NetworkSecurity", username="hiten95", mlflow = True)


class ModelTrainer:
    def __init__(self, model_trainer_config, data_transformation_artifact):
        try:
            self.model_trainer_config = model_trainer_config
            self.data_transformation_artifact = data_transformation_artifact
        except Exception as e:
            raise NetworkSecurityException(e, sys) from e

    def track_mlflow(self, best_model, classification_train_metric):
        import mlflow
        import mlflow.sklearn

        mlflow.set_tracking_uri("http://localhost:5000")
        mlflow.set_experiment("NetworkSecurity")

        with mlflow.start_run():
            mlflow.log_param("model", best_model.__class__.__name__)
            mlflow.log_metric("train_accuracy", classification_train_metric.accuracy)
            mlflow.log_metric("train_precision", classification_train_metric.precision)
            mlflow.log_metric("train_recall", classification_train_metric.recall)
            mlflow.log_metric("train_f1_score", classification_train_metric.f1_score)

            # Log the model
            mlflow.sklearn.log_model(best_model, "model")
    
    def train_model(self, x_train, y_train, x_test, y_test):
        models = {
            "RandomForest": RandomForestClassifier(verbose=1),
            "DecisionTree": DecisionTreeClassifier(),
            "GradientBoosting": GradientBoostingClassifier(),
            "LogisticRegression": LogisticRegression(),
            "AdaBoost": AdaBoostClassifier(),
        } 
        params = {
            "DecisionTree": {
                
                'criterion': ['gini', 'entropy'],
                'splitter': ['best', 'random'],
                'max_features': ['auto', 'sqrt', 'log2'],
            },
            "RandomForest": {
                'n_estimators': [50, 100, 200],
                'criterion': ['gini', 'entropy'],
                'max_features': ['auto', 'sqrt', 'log2'],
            },
            "GradientBoosting": {
                'learning_rate': [0.01, 0.1, 0.2],
                'n_estimators': [100, 200, 300],
                'subsample': [0.8, 0.9, 1.0],
            },
            "LogisticRegression": {
                'penalty': ['l1', 'l2', 'elasticnet', 'none'],
                'C': [0.01, 0.1, 1, 10],
                'solver': ['newton-cg', 'lbfgs', 'liblinear', 'sag', 'saga'],
            },
            "AdaBoost": {
                'n_estimators': [50, 100, 200],
                'learning_rate': [0.01, 0.1, 1],
            }
        }
        model_report: dict = evaluate_models(x_train=x_train, y_train=y_train, x_test=x_test, y_test=y_test, models=models, params=params)
        return model_report

        ## to get best model score from dict
        best_model_score = max(sorted(model_report.values()), key=lambda x: x['test_model_score'].f1_score)

        best_model_name = list(model_report.keys())[list(model_report.values()).index(best_model_score)]
        best_model = models[best_model_name]

        y_train_pred = models[best_model_name].predict(x_train)
        y_test_pred = models[best_model_name].predict(x_test)

        classification_train_metric = get_classification_score(y_true=y_train, y_pred=y_train_pred)
        
        ## track the mlflow
        self.track_mlflow(best_model, classification_train_metric)
        y_test_pred = models[best_model_name].predict(x_test)
        classification_test_metric = get_classification_score(y_true=y_test, y_pred=y_test_pred)
        
        self.track_mlflow(best_model, classification_test_metric)
        








        preprocessor = load_object(file_path=self.data_transformation_artifact.preprocessed_object_file_path)

        model_dir_path = os.path.dirname(self.model_trainer_config.trained_model_file_path)
        os.makedirs(model_dir_path, exist_ok=True)

        Network_Model = NetworkModel(preprocessor=preprocessor, model=models[best_model_name])
        save_object(file_path=self.model_trainer_config.trained_model_file_path, obj=Network_Model)
        
        os.makedirs("final_model", exist_ok=True)
        save_object("final_model/model.pkl", best_model)
        save_object("final_model/preprocessor.pkl", preprocessor)
        

        ## model trainer artifact
        Model_trainer_artifact = ModelTrainerArtifact(
            trained_model_file_path=self.model_trainer_config.trained_model_file_path,
            train_metric_artifact=classification_train_metric,
            test_metric_artifact=classification_test_metric
        )



    def initiate_model_trainer(self):
        try:
            train_file_path = self.data_transformation_artifact.transformed_train_file_path
            test_file_path = self.data_transformation_artifact.transformed_test_file_path

            #loading training array and testing array 
            train_arr = load_numpy_array_data(train_file_path)
            test_arr = load_numpy_array_data(test_file_path)
            
            x_train, y_train, x_test, y_test = (
                train_arr[:, :-1], 
                train_arr[:, -1], 
                test_arr[:, :-1], 
                test_arr[:, -1]
            )

            model = self.model_trainer_config.model
            model.fit(x_train, y_train)

        except Exception as e:
            raise NetworkSecurityException(e, sys) from e

    