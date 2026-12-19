import pandas as pd
import pytest

from build_candidate import check_quality
from networksecurity.monitoring import Monitor


def test_candidate_gate():
    report = {
        "test_rows": 1145,
        "test": {"f1_score": 0.96},
        "classification": {"-1": {"recall": 0.96}},
    }
    check_quality(report)
    report["classification"]["-1"]["recall"] = 0.90
    with pytest.raises(ValueError):
        check_quality(report)


def test_windowed_drift():
    monitor = Monitor()
    baseline = {"port": [0, 0, 1]}
    monitor.observe(pd.DataFrame({"port": [-1] * 501}), [-1] * 501, baseline)
    assert monitor.windows == 1 and monitor.pending == 1
    assert b"phishguard_drift_features 1" in monitor.metrics().body
    monitor.observe(pd.DataFrame({"port": [1] * 499}), [1] * 499, baseline)
    assert monitor.windows == 2 and not monitor.pending
    assert b"phishguard_drift_features 0" in monitor.metrics().body
