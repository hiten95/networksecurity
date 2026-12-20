# PhishGuard operations guide

Run commands from the repository root after completing the [quickstart](../README.md#quickstart).

## Prepare data from MongoDB

Set MONGO_DB_URL in a local .env file using .env.example as a guide.
Run `uv run --locked python prepare_data.py` to read the collection and write
a fresh Artifacts/<run>/ directory. This command stops before classifier training.
Use `push_data.py` only to populate an empty collection.

The feature store preserves source rows without MongoDB IDs. For training, each
distinct labeled row counts once. Conflicting labels for the same feature vector
are set aside in data_ingestion/ingested/conflicting_labels.csv. Review the counts
in summary.yaml. Metrics on the resulting stratified split describe unique,
unambiguous examples and may differ from metrics on the full population.

The validation report compares category frequencies between train and test
with Bonferroni-adjusted p-values (family threshold 0.05). A flag blocks
transformation. This comparison does not measure changes over time.
The imputer learns modes from training features only. Each NumPy array
contains 30 features in schema order followed by Result (-1 or 1).

## Train and inspect a model

From the project root, replace the example directory with a completed data preparation run.

```powershell
uv run --locked python train_model.py Artifacts/20261219_102208_405899
uv run --locked mlflow ui --backend-store-uri sqlite:///./.mlflow/tracking.db --host 127.0.0.1 --port 5001
```

Open http://127.0.0.1:5001 and select NetworkSecurity. The registry and experiment
artifacts live under .mlflow on this computer. Each successful run registers a
new version and replaces the three serving files in final_model. Use only trusted
local model files. Running main.py also refreshes data from MongoDB first.

Five stratified folds on the validated training CSV select hyperparameters
and the classifier by macro F1. Each fold fits its own imputer. The winner
is refitted on the training split before holdout evaluation. In the new
Artifacts/<run>/model_trainer folder, evaluation.yaml records each grid,
scores and a confusion matrix (actual rows, predicted columns, order -1, 1).
importance.csv measures holdout macro F1 loss after shuffling each feature
five times. Open Artifacts → performance.png in the completed MLflow run to see
the generated chart, also saved next to evaluation.yaml. version.yaml identifies the registry version and run.
Repeated tuning against these results requires a fresh independent test set.

## Run the PhishGuard dashboard

From the project root, run `uv run --locked python app.py` and open
http://127.0.0.1:8000/ or http://127.0.0.1:8000/docs. Select Try example
to exercise either prediction mode. The application reads local model files
and requires no database connection. Restart after publishing a new model.
A new installation must train first or restore the trusted final_model
directory including dashboard.yaml. The model directory is ignored by Git.

- POST /api/predict takes a JSON object with 30 named integer feature codes.
- POST /predict takes a multipart file named file. Use ?output=csv to download
  inputs with predictions. The dashboard download contains row numbers, labels
  and scores. Rows start at 1 after the header.
- GET /sample.csv provides example inputs. Optional Result labels are ignored
  on batch upload. Supply all features as -1, 0 or 1 using the training encoding.
- GET /api/model returns metrics and feature names. GET /health checks readiness.

The app interprets -1 as phishing and +1 as legitimate. The score is the
model output for the predicted class, not a calibrated probability. Do not
use it as a guarantee of website safety. Training runs from the CLI only.

## Production image and controlled releases

Run from the project root after publishing a trusted model locally.

```powershell
docker build -t phishguard:phase5 .
docker run -d --name phishguard-phase5 --read-only --tmpfs /tmp:rw,noexec,nosuid,size=64m --cap-drop ALL --security-opt no-new-privileges -p 127.0.0.1:8080:8000 phishguard:phase5
python ops/smoke.py http://127.0.0.1:8080
```

Open http://127.0.0.1:8080/ or stop the container with
`docker stop phishguard-phase5`. Restart it with `docker start phishguard-phase5`.
The image excludes credentials, full datasets, MLflow and training dependencies.
It serves the three files from final_model. Rebuild to change models.

### Monitoring

Scrape /metrics with Prometheus on a private network. Counters reset when the
single worker restarts. The feature TV gauges compare non-overlapping windows
of 500 scored rows to the training proportions across -1, 0 and 1. Wait for
phishguard_drift_windows_total > 0 before interpreting phishguard_drift_features.
Investigate a total variation distance >= 0.15. This is a review threshold,
not an accuracy estimate. Metrics collection does not trigger model replacement.
The service has no public authentication or TLS termination. Keep it on loopback.
No remote monitoring or notifications are configured.

### Candidate and release policy

Run `uv run --locked python build_candidate.py` to train in candidates/<id> from
the checked-in CSV. The candidate has its own registry and never writes the
local active model. CI runs tests, training and container smoke checks on main
pushes and pull requests. Scheduled monthly training is opt-in via the repository
variable ENABLE_RETRAINING=true. Update the labeled CSV through review first.
Candidate gates require macro F1 >= 0.95, phishing recall >= 0.94 and at least
1,000 holdout rows. Repeated evaluations on this split are regression checks.
Use independent labels to assess real-world performance.

AWS deployment is disabled by default. Verify AWS plan, expiration, remaining
credits, GitHub Actions minutes and artifact storage before enabling. No AWS
resources are provisioned. No ECR repository or static AWS credentials are used.
Rotate any secrets previously committed before publishing the repository.

1. Use a dedicated existing Linux x64 EC2 runner with Docker and Python 3.
   Restrict runner access to trusted release workflows only. Never attach a
   persistent privileged runner to untrusted public pull requests.
2. Protect main and the GitHub production environment with required reviewers.
   Restrict deployment to main. Set ENABLE_AWS_DEPLOY=true only after these checks.
3. Manually dispatch PhishGuard on main with deploy selected. Review the metrics
   before approval. A one-day artifact transports the tested image to the runner.
4. The release script checks the image on a temporary local port, switches the
   service on 127.0.0.1:8080, and restores the previous container if the new
   smoke test fails. Expect brief downtime. For later rollback, run
   `bash ops/release.sh "$(docker inspect --format '{{.Image}}' PREVIOUS_CONTAINER)"`
   with the previous name from the release log. Review retained containers
   and disk usage manually. Use an SSH tunnel to access the private dashboard.
