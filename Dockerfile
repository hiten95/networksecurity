FROM ghcr.io/astral-sh/uv:0.11.23 AS uv
FROM python:3.13-slim-bookworm AS dependencies
COPY --from=uv /uv /usr/local/bin/uv
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-default-groups --no-install-project --no-cache

FROM python:3.13-slim-bookworm
WORKDIR /app
ENV PATH="/app/.venv/bin:$PATH" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1
COPY --from=dependencies /app/.venv /app/.venv
COPY app.py ./
COPY networksecurity/ networksecurity/
COPY templates/ templates/
COPY static/ static/
COPY data_schema/ data_schema/
COPY final_model/model.pkl final_model/preprocessor.pkl final_model/dashboard.yaml ./final_model/
RUN chmod -R a+rX final_model
USER 10001:10001
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=8s --start-period=40s --retries=3 CMD ["python","-c","import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health',timeout=6)"]
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000", "--limit-concurrency", "32", "--no-server-header"]
