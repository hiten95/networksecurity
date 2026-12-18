import sys
import os

import cerifi
ca = certifi.where()

from dotenv import load_dotenv
load_dotenv()
mongo_db_url = os.getenv("MONGO_DB_URL")

print(mongo_db_url)

import pymongo

from networksecurity.exception.exception import NetworkSecurityException
from networksecurity.logging.logger import logging
from networksecurity.pipeline.training_pipeline import TrainingPipeline

from fastapi.middleware.cors import CORSMiddleware
from fastapi import FastAPI, Request,File, UploadFile
from fastapi.responses import Response

from uvicorn import run as app_run

from starlette.responses import RedirectResponse

import pandas as pd

from networksecurity.utils.main_utils.utils import load_object



client = pymongo.MongoClient(mongo_db_url, tlsCAFile=ca)

from networksecurity.constant.training_pipeline import MONGO_DB_COLLECTION_NAME, MONGO_DB_DATABASE_NAME


database = client[MONGO_DB_DATABASE_NAME]
collection = database[MONGO_DB_COLLECTION_NAME]


app = FastAPI()
origins = ["*"]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
from fastapi.templating import Jinja2Templates
templates = Jinja2Templates(directory="templates")

@ app.get("/", tags=["authentication"]) 
@app.get("/", tags=["authentication"])
async def index():
    return RedirectResponse(url="/docs")

@app.get("/train"):
async def train_route():
    try:
        training_pipeline = TrainingPipeline(training_pipeline_config=None)
        training_pipeline.start_training_pipeline()
        return Response(content="Training pipeline completed successfully.", status_code=200)
    except Exception as e:
        raise NetworkSecurityException(e, sys) from e

@app.get("/predict")
async def predict_route(request: Request,file: UploadFile = File(...)):
    try:
        df = pd.read_csv(file.file)
        preprocessor = load_object("final_model/preprocessor.pkl")
        final_model = load_object("final_model/model.pkl")

        print(df.iloc[0])

        network_model = NetworkModel(preprocessor=preprocessor, model=final_model)
        y_pred = network_model.predict(df)

        print(f"Prediction: {y_pred}")

        df['predicted_colums'] = y_pred

        print(f"Prediction: {df['predicted_colums']}")

        df.to_csv("prediction_output/output.csv", index=False)

        table_html = df.to_html(classes='table table-striped', index=False)

        return templates.TemplateResponse("prediction.html", {"request": request, "table_html": table_html})



    except Exception as e:
        raise NetworkSecurityException(e, sys) from e


if __name__ == "__main__":
    try:
        app_run(app, host="0.0.0.0", port=8000)
    except Exception as e:
        raise NetworkSecurityException(e, sys) from e
    