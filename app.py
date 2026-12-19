"""Local inference API for the published phishing classifier."""

import csv
import io
from functools import lru_cache
from typing import Literal

import pandas as pd
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import ConfigDict, StrictInt, create_model

from networksecurity.components.schema import schema_columns
from networksecurity.constant.training_pipeline import (
    MODEL_FILE_NAME,
    PREPROCESSOR_FILE_NAME,
    PROJECT_ROOT,
    SAVED_MODEL_DIR,
    TARGET_COLUMN,
)
from networksecurity.dashboard import fingerprints
from networksecurity.monitoring import Monitor
from networksecurity.utils.main_utils.utils import load_object, read_yaml_file

app = FastAPI(
    title="PhishGuard",
    version="1.0",
    description=(
        "Classify encoded website features. -1 means likely phishing, +1 likely legitimate. "
        "This model does not fetch URLs. Scores are model votes, not safety guarantees."
    ),
)
monitor = Monitor()
app.middleware("http")(monitor.dispatch)
app.get("/metrics", include_in_schema=False)(monitor.metrics)
app.mount("/static", StaticFiles(directory=PROJECT_ROOT / "static"), name="static")
DIRECTORY = PROJECT_ROOT / SAVED_MODEL_DIR
FIELDS = [name for name in schema_columns() if name != TARGET_COLUMN]
LIMIT = 5 * 1024 * 1024
MAX_ROWS = 15000
Record = create_model(
    "WebsiteFeatures",
    __config__=ConfigDict(extra="forbid"),
    **{key: (StrictInt, ...) for key in FIELDS},
)


@lru_cache(maxsize=1)
def published():
    try:
        report = read_yaml_file(DIRECTORY / "dashboard.yaml")
        if report.pop("files") != fingerprints(DIRECTORY):
            raise ValueError("Mismatched files")
        prep = load_object(DIRECTORY / PREPROCESSOR_FILE_NAME)
        model = load_object(DIRECTORY / MODEL_FILE_NAME)
        if list(prep.feature_names_in_) != FIELDS or list(model.classes_) != [-1, 1]:
            raise ValueError("Incompatible schema")
        return prep, model, report
    except Exception as exc:
        raise HTTPException(
            503, "Model unavailable. Publish a complete model and restart."
        ) from exc


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(PROJECT_ROOT / "templates" / "dashboard.html")


@app.get("/api/model")
def model_info():
    """Return the loaded model's holdout metrics, field order and upload limits."""
    info = published()[2].copy()
    info.pop("baseline", None)
    return {**info, "fields": FIELDS, "max_rows": MAX_ROWS, "max_bytes": LIMIT}


@app.get("/health")
def health():
    return {"status": "ready", "version": published()[2]["version"]}


@app.get("/sample.csv", response_class=Response)
def sample():
    """Download five example feature rows without target labels."""
    return FileResponse(
        PROJECT_ROOT / "static" / "sample.csv", filename="sample.csv", media_type="text/csv"
    )


def classify(rows):
    prep, model, report = published()
    frame = pd.DataFrame(rows, columns=FIELDS)
    votes = model.predict_proba(prep.transform(frame))
    monitor.observe(frame, model.classes_[votes.argmax(axis=1)], report.get("baseline"))
    return [
        {"row": i, "prediction": -1 if a >= b else 1, "score": round(float(max(a, b)), 6)}
        for i, (a, b) in enumerate(votes, 1)
    ]


@app.post("/api/predict")
def single(record: Record):
    """Predict one complete record of 30 integer codes (-1, 0 or 1)."""
    values = record.model_dump()
    if not all(v in (-1, 0, 1) for v in values.values()):
        raise HTTPException(422, "Use only -1, 0 or 1.")
    return classify([values])[0]


def parse_csv(content):
    try:
        reader = csv.reader(io.StringIO(content.decode("utf-8-sig"), newline=""), strict=True)
        header = next(reader, [])
        if len(set(header)) != len(header):
            raise HTTPException(422, "Duplicate column names. Check the CSV header.")
        if set(header) - {TARGET_COLUMN} != set(FIELDS):
            missing = [f for f in FIELDS if f not in header]
            detail = "Missing " + ", ".join(missing[:3]) if missing else "Unexpected columns"
            raise HTTPException(422, detail + ". Use the sample CSV header.")
        indices = [header.index(name) for name in FIELDS]
        rows = []
        for line, row in enumerate(reader, 2):
            if not row:
                continue
            if len(rows) >= MAX_ROWS:
                raise HTTPException(413, "Use at most 15,000 records.")
            if len(row) != len(header):
                raise HTTPException(422, f"Row {line} has the wrong column count.")
            values = []
            for key, idx in zip(FIELDS, indices, strict=True):
                code = row[idx].strip()
                if code not in ("-1", "0", "1"):
                    raise HTTPException(422, f"Row {line}, {key}: expected -1, 0 or 1.")
                values.append(int(code))
            rows.append(values)
        if not rows:
            raise HTTPException(422, "Include at least one data row.")
        return rows
    except (UnicodeError, csv.Error) as exc:
        raise HTTPException(422, "Upload a valid UTF-8 CSV.") from exc


@app.post("/predict")
def batch(file: UploadFile, output: Literal["json", "csv"] = "json"):
    """Upload a UTF-8 CSV (5 MiB, 15,000 rows). Optional Result labels are ignored."""
    if not (file.filename or "").lower().endswith(".csv"):
        raise HTTPException(415, "Choose a .csv file.")
    content = file.file.read(LIMIT + 1)
    if len(content) > LIMIT:
        raise HTTPException(413, "File exceeds 5 MiB.")
    rows = parse_csv(content)
    results = classify(rows)
    if output == "csv":
        stream = io.StringIO()
        writer = csv.writer(stream)
        writer.writerow(["row", *FIELDS, "prediction", "score"])
        for values, result in zip(rows, results, strict=True):
            writer.writerow([result["row"], *values, result["prediction"], result["score"]])
        return Response(
            stream.getvalue(),
            media_type="text/csv",
            headers={"Content-Disposition": "attachment; filename=predictions.csv"},
        )
    return {"results": results}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
