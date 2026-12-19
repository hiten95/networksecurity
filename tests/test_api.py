import csv
from io import StringIO

import pytest
from fastapi.testclient import TestClient

import app

client = TestClient(app.app)
sample = (app.PROJECT_ROOT / "static/sample.csv").read_bytes()


def upload(data, url="/predict"):
    return client.post(url, files={"file": ("records.csv", data, "text/csv")})


def test_inputs():
    assert client.get("/").status_code == 200
    assert client.get("/sample.csv").content == sample
    assert client.get("/openapi.json").status_code == 200
    assert client.post("/api/predict", json={}).status_code == 422
    assert upload(sample.replace(b"URL_Length", b"port")).status_code == 422
    assert upload(sample.replace(b"-1", b"2", 1)).status_code == 422
    assert upload(b"\xff").status_code == 422
    assert upload(b"x" * (app.LIMIT + 1)).status_code == 413


@pytest.mark.skipif(
    not (app.DIRECTORY / "dashboard.yaml").exists(), reason="Requires published model"
)
def test_serving():
    assert client.get("/health").json()["status"] == "ready"
    assert client.get("/api/model").json()["fields"] == app.FIELDS
    first = next(csv.DictReader(StringIO(sample.decode())))
    record = {k: int(v) for k, v in first.items()}
    prediction = client.post("/api/predict", json=record).json()
    assert prediction["prediction"] in (-1, 1)
    results = upload(sample).json()["results"]
    assert len(results) == 5 and results[0] == prediction
    download = upload(sample, "/predict?output=csv")
    assert "attachment" in download.headers["content-disposition"]
    assert len(download.text.splitlines()) == 6
    full = upload((app.PROJECT_ROOT / "Network_Data" / "phisingData.csv").read_bytes())
    assert len(full.json()["results"]) == 11055
