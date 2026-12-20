"""Local MLflow tracking and model registry. No hosted service required."""

from hashlib import sha256
from importlib.metadata import version

from networksecurity.utils.main_utils.utils import write_yaml_file

NAME = "NetworkSecurity"


def record_run(config, pipeline, report, data):
    import mlflow.sklearn
    from mlflow.tracking import MlflowClient

    from networksecurity.components.visualization import render_performance

    root = (config.model_dir.parent / ".mlflow").resolve()
    root.mkdir(exist_ok=True, parents=True)
    uri = f"sqlite:///{(root / 'tracking.db').as_posix()}"
    client = MlflowClient(tracking_uri=uri, registry_uri=uri)
    experiment = client.get_experiment_by_name(NAME)
    experiment_id = (
        experiment.experiment_id
        if experiment
        else client.create_experiment(NAME, artifact_location=(root / "artifacts").as_uri())
    )
    winner = report["winner"]
    run = client.create_run(experiment_id, run_name=winner)
    run_id = run.info.run_id
    out = config.model_trainer_dir
    try:
        for key in ("winner", "folds", "seed", "train_rows", "test_rows", "scoring"):
            client.log_param(run_id, key, report[key])
        for split, path in (
            ("train", data.valid_train_file_path),
            ("test", data.valid_test_file_path),
        ):
            client.log_param(run_id, split + "_sha256", sha256(path.read_bytes()).hexdigest())
            for metric, value in report[split].items():
                client.log_metric(run_id, f"{split}_{metric}", value)
        client.log_metric(run_id, "test_accuracy", report["accuracy"])
        for name, result in report["models"].items():
            client.log_metric(run_id, f"{name}_cv_f1", result["cv_f1"])
            client.log_param(run_id, f"{name}_params", str(result["best_params"]))
        packages = ["scikit-learn", "numpy", "pandas", "scipy", "skops"]
        mlflow.sklearn.save_model(
            pipeline,
            str(out / "pipeline"),
            # Only export pipelines built in this process from our estimator grid.
            skops_trusted_types=["numpy.dtype", "sklearn.tree._tree.Tree"],
            pip_requirements=[f"{p}=={version(p)}" for p in packages],
        )
        render_performance(report, out)
        client.log_artifacts(run_id, str(out))
        if not client.search_registered_models(filter_string=f"name = '{NAME}'"):
            client.create_registered_model(NAME)
        registered = client.create_model_version(
            NAME,
            source=run.info.artifact_uri.rstrip("/") + "/pipeline",
            run_id=run_id,
        )
        write_yaml_file(
            out / "version.yaml",
            {
                "name": NAME,
                "version": str(registered.version),
                "run_id": run_id,
                "source": str(data.valid_train_file_path.parent),
            },
        )
        client.set_terminated(run_id)
    except Exception:
        client.set_terminated(run_id, status="FAILED")
        raise
