import asyncio
from importlib import import_module

import pytest


@pytest.mark.parametrize(
    "module",
    "networksecurity dotenv yaml numpy pandas scipy.stats sklearn pymongo certifi requests "
    "mlflow dagshub fastapi uvicorn python_multipart jinja2 starlette".split(),
)
def test_runtime_import(module):
    import_module(module)


def test_csv_upload_route():
    from fastapi import FastAPI, UploadFile
    from httpx import ASGITransport, AsyncClient

    app = FastAPI()

    @app.post("/upload")
    def upload(file: UploadFile):
        return file.filename

    async def send_csv():
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            return await client.post("/upload", files={"file": ("sample.csv", b"x\n1\n")})

    response = asyncio.run(send_csv())
    assert response.status_code == 200
    assert response.json() == "sample.csv"
