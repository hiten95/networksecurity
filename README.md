# PhishGuard

**Phishing detection from 30 encoded website features** · Python 3.13 · FastAPI · scikit-learn · MLflow · Docker

PhishGuard classifies one record or a batch of CSV rows, shows the model vote for each prediction, and exports results. The dashboard also lets you compare five classifiers, inspect errors by class, and see which features influenced predictions most.

[Quickstart](#quickstart) · [API](#prediction-api) · [Evaluation](#evaluation) · [Operations guide](docs/operations.md) · [Contributing](CONTRIBUTING.md)

> **Input matters.** PhishGuard accepts numeric feature codes. It does not visit URLs or extract features from websites. A predicted label is not a guarantee that a website is safe.

![PhishGuard analyzer with batch CSV upload, single-record input and Random Forest metrics](docs/images/analyze.png)

<details>
<summary>See the model performance dashboard</summary>

![Performance page with classifier rankings, confusion matrix and feature importance](docs/images/performance.png)

</details>

## Quickstart

Install **Python 3.13**, **Git**, and **uv**. The included CSV is enough to train and run the app locally. MongoDB, AWS, and Docker are optional.

```sh
git clone https://github.com/hiten95/networksecurity.git
cd networksecurity
uv sync --locked
```

On a fresh clone, train a candidate and copy its serving files into place. Model binaries are excluded from Git. This command stops if an active model directory already exists.

```sh
uv run --locked python -c "from build_candidate import build; from shutil import copytree; copytree(build(), 'final_model')"
```

If you already have a trusted model, preprocessor, and dashboard metadata in `final_model/`, skip the training command. Start the application with

```sh
uv run --locked python app.py
```

Open the [dashboard](http://127.0.0.1:8000/) and select **Try example**. The sample contains five records. Choose **Single record** to edit individual features or **Performance** to explore the published model. [Interactive API docs](http://127.0.0.1:8000/docs) run on the same server.

## Prediction API

Use the [sample CSV](static/sample.csv) as a header template. All 30 feature columns are required. Values must be integers from the dataset encoding (`-1`, `0`, `1`). The batch endpoint ignores an optional `Result` column. Files must be UTF-8 CSVs up to 5 MiB and 15,000 rows.

```sh
curl -f -F "file=@static/sample.csv" "http://127.0.0.1:8000/predict?output=csv" -o predictions.csv
```

On Windows PowerShell, use `curl.exe`. Rows are numbered from 1 after the header. A prediction of `-1` means likely phishing and `1` means likely legitimate. The score is the winning class vote, not a calibrated probability.

| Method | Endpoint | Purpose |
| --- | --- | --- |
| POST | `/api/predict` | Classify one JSON object keyed by feature name |
| POST | `/predict` | Classify a multipart CSV in the `file` field, returning JSON by default |
| GET | `/api/model` | Inspect the model version, field order, limits and evaluation |
| GET | `/health` | Check model readiness |
| GET | `/metrics` | Read request, prediction and drift metrics |

## How training works

```mermaid
flowchart LR
    A[CSV or MongoDB] --> B[Validate feature codes]
    B --> C[Remove duplicates and isolate conflicts]
    C --> D[Stratified split]
    D --> E[Drift check]
    E --> F[Five-fold model selection]
    F --> G[Holdout evaluation]
    G --> H[Local MLflow registry]
    H --> I[Serving files]
    I --> J[FastAPI dashboard]
```

The training pipeline fits a most-frequent imputer separately inside each fold. It ranks 19 parameter combinations by macro F1, giving each class equal weight. Only the selected classifier is evaluated on the holdout set.

## Evaluation

The reference run used 11,055 source rows. Removing 5,206 exact duplicates and setting aside 128 distinct rows with contradictory labels left 5,721 examples. The stratified split used 4,576 for training and 1,145 for testing.

![MLflow evaluation report showing classifier comparison, top five features and holdout errors](docs/images/evaluation.png)

Every successful training run generates its own [evaluation graphic](networksecurity/components/visualization.py). In MLflow, open **NetworkSecurity → Runs**, select a completed run, then choose **Artifacts → performance.png**. The chart uses that run’s scores and feature importance. The README shows the reference run.

| Classifier | Mean validation macro F1 |
| --- | ---: |
| **Random Forest** | **96.35%** |
| Gradient Boosting | 95.93% |
| AdaBoost | 94.51% |
| Decision Tree | 94.35% |
| Logistic Regression | 93.48% |

**Random Forest classified 1,100 of 1,145 holdout examples correctly** (96.07% accuracy and 96.07% macro F1).

| Actual class | Predicted phishing | Predicted legitimate |
| --- | ---: | ---: |
| Phishing | 567 | 24 |
| Legitimate | 21 | 533 |

The model missed 24 phishing examples. These results describe unique, unambiguous records in a historical dataset. They do not establish performance on current traffic. Use fresh labeled data before making operational decisions.

## Development and deployment

| Task | Entry point |
| --- | --- |
| Prepare data from MongoDB | [prepare_data.py](prepare_data.py) |
| Train from a validated split | [train_model.py](train_model.py) |
| Build an isolated candidate from CSV | [build_candidate.py](build_candidate.py) |
| Inspect data and model stages | [networksecurity/components](networksecurity/components) |
| Run regression tests | [tests](tests) |
| Build and verify a container | [Dockerfile](Dockerfile) and [smoke test](ops/smoke.py) |
| Review CI and manual release controls | [GitHub Actions workflow](.github/workflows/main.yml) |

The [operations guide](docs/operations.md) covers MongoDB, local MLflow, Docker, drift monitoring, release thresholds and rollback. Cloud deployment and monthly retraining are disabled by default. The service is intended for private access and has no built-in authentication or TLS termination.

## Dataset credit

The [included CSV](Network_Data/phisingData.csv) uses the Phishing Websites dataset by Rami Mohammad and Lee McCluskey (2012), [UCI Machine Learning Repository](https://doi.org/10.24432/C51W2X), distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The project uses CSV format with the target named `Result`. Deduplication and conflict filtering apply to derived training data. This attribution covers the dataset only.
