"""Run the data stages only, without fitting a classifier or publishing a model."""

from networksecurity.pipeline.training_pipeline import TrainingPipeline

if __name__ == "__main__":
    pipeline = TrainingPipeline()
    pipeline.prepare_data()
    print(pipeline.training_pipeline_config.artifact_dir)
