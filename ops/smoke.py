"""Check readiness and a real inference before accepting a release."""

import csv
import json
import sys
import time
from io import StringIO
from urllib.request import Request, urlopen


def check(base):
    for _ in range(30):
        try:
            with urlopen(base + "/health", timeout=5) as response:
                if json.load(response)["status"] == "ready":
                    break
        except OSError:
            pass
        time.sleep(2)
    else:
        raise RuntimeError("Readiness timeout")
    with urlopen(base + "/sample.csv", timeout=5) as response:
        row = next(csv.DictReader(StringIO(response.read().decode())))
    payload = json.dumps({k: int(v) for k, v in row.items()}).encode()
    request = Request(base + "/api/predict", payload, {"Content-Type": "application/json"})
    with urlopen(request, timeout=10) as response:
        result = json.load(response)
        if result["prediction"] not in (-1, 1) or not 0.5 <= result["score"] <= 1:
            raise RuntimeError("Invalid prediction")
    with urlopen(base + "/metrics", timeout=5) as response:
        if b"phishguard_predictions_total" not in response.read():
            raise RuntimeError("Metrics unavailable")
    print("Readiness, inference and metrics passed")


if __name__ == "__main__":
    check(sys.argv[1])
