import logging as stdlib
from logging.handlers import RotatingFileHandler
from pathlib import Path

from networksecurity.constant.training_pipeline import PROJECT_ROOT
from networksecurity.exception.exception import redact


class SafeFormatter(stdlib.Formatter):
    def format(self, record: stdlib.LogRecord) -> str:
        return redact(super().format(record))


def configure_logger(directory: Path | None = None, *, name: str = "networksecurity"):
    log = stdlib.getLogger(name)
    if log.handlers:
        return log
    log.setLevel(stdlib.INFO)
    log.propagate = False
    formatter = SafeFormatter("%(asctime)s %(levelname)s %(name)s %(message)s")
    console = stdlib.StreamHandler()
    console.setFormatter(formatter)
    log.addHandler(console)
    if directory is not None:
        directory.mkdir(parents=True, exist_ok=True)
        handler = RotatingFileHandler(
            directory / "pipeline.log",
            maxBytes=5_000_000,
            backupCount=3,
            encoding="utf-8",
            delay=True,
        )
        handler.setFormatter(formatter)
        log.addHandler(handler)
    return log


logger = configure_logger(PROJECT_ROOT / "logs")
logging = logger
