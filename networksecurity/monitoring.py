"""Per-process counters and aggregate feature drift. Never retain input records."""

from collections import Counter
from threading import Lock
from time import monotonic

from fastapi.responses import PlainTextResponse

WINDOW = 500
THRESHOLD = 0.15


class Monitor:
    def __init__(self):
        self.lock = Lock()
        self.requests = Counter()
        self.seconds = 0.0
        self.labels = Counter()
        self.pending = 0
        self.counts = {}
        self.windows = 0
        self.drift = {}

    def observe(self, frame, predictions, baseline):
        with self.lock:
            self.labels.update(int(value) for value in predictions)
            if not baseline:
                return
            start = 0
            while start < len(frame):
                part = frame.iloc[start : start + WINDOW - self.pending]
                for key in baseline:
                    self.counts.setdefault(key, Counter()).update(part[key].tolist())
                self.pending += len(part)
                start += len(part)
                if self.pending == WINDOW:
                    self.drift = {
                        name: sum(
                            abs(self.counts[name][i] / WINDOW - reference[i + 1])
                            for i in (-1, 0, 1)
                        )
                        / 2
                        for name, reference in baseline.items()
                    }
                    self.windows += 1
                    self.pending = 0
                    self.counts.clear()

    def metrics(self):
        with self.lock:
            lines = [
                f'phishguard_http_requests_total{{status="{code}"}} {count}'
                for code, count in sorted(self.requests.items())
            ]
            lines.extend(
                [
                    f"phishguard_http_seconds_total {self.seconds:.6f}",
                    f"phishguard_drift_windows_total {self.windows}",
                    f"phishguard_drift_features {sum(v >= THRESHOLD for v in self.drift.values())}",
                ]
            )
            for label in (-1, 1):
                lines.append(
                    f'phishguard_predictions_total{{label="{label}"}} {self.labels[label]}'
                )
            for name, value in self.drift.items():
                lines.append(f'phishguard_feature_tv{{feature="{name}"}} {value:.6f}')
        return PlainTextResponse("\n".join(lines) + "\n", media_type="text/plain; version=0.0.4")

    async def dispatch(self, request, call_next):
        started = monotonic()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            return response
        finally:
            with self.lock:
                self.requests[status] += 1
                self.seconds += monotonic() - started
