# Contributing to PhishGuard

Start with the [quickstart](README.md#quickstart). Use a short-lived branch and keep each pull request focused on one change. For dependency changes, use `uv add` or `uv add --dev` and include both `pyproject.toml` and `uv.lock`.

## Before opening a pull request

```sh
uv lock --check
uv run --locked ruff check networksecurity tests ops *.py
uv run --locked python -m pytest -q
```

The serving integration test requires a local model and is skipped when the model is absent. Tests otherwise use local fixtures and temporary directories. Do not point tests at a live database.

- For API changes, include a request example and test invalid input.
- For training changes, report the data split, cross-validation score and phishing recall. Keep the holdout separate from parameter selection.
- For UI changes, include a screenshot without private data.
- For deployment changes, run the [container smoke check](docs/operations.md#production-image-and-controlled-releases).

Keep credentials, generated models, logs and customer uploads out of commits. Use synthetic examples when reporting bugs. For a suspected credential leak, revoke the credential immediately and contact the maintainer privately.
