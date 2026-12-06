import os
import pickle
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict, FiniteFloat
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted


class ListingInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    accommodates: FiniteFloat | None = None
    bedrooms: FiniteFloat | None = None
    beds: FiniteFloat | None = None
    bathrooms: FiniteFloat | None = None
    minimum_nights: FiniteFloat | None = None
    latitude: FiniteFloat | None = None
    longitude: FiniteFloat | None = None
    room_type: str | None = None
    property_type: str | None = None
    neighbourhood_cleansed: str | None = None
    neighbourhood_group_cleansed: str | None = None
    neighbourhood: str | None = None
    bathrooms_text: str | None = None
    instant_bookable: str | bool | None = None


class PredictionOutput(BaseModel):
    price_gbp: float


@asynccontextmanager
async def lifespan(app: FastAPI):
    model_path = Path(os.getenv("MODEL_PATH", "model.pkl"))
    try:
        with model_path.open("rb") as file:
            model = pickle.load(file)
    except FileNotFoundError as exc:
        raise RuntimeError(f"Модель не найдена: {model_path}. Сначала запустите train") from exc

    if not isinstance(model, Pipeline):
        raise RuntimeError(f"Артефакт {model_path} должен содержать sklearn Pipeline")
    check_is_fitted(model)
    app.state.model = model
    yield


app = FastAPI(title="Inside Airbnb London", lifespan=lifespan)


@app.post("/predict", response_model=PredictionOutput)
def predict(listing: ListingInput, request: Request) -> PredictionOutput:
    model = request.app.state.model
    features = listing.model_dump(exclude_none=True)
    if not any(name in features for name in model.feature_names_in_):
        raise HTTPException(status_code=422, detail="Передайте хотя бы один признак модели")

    row = pd.DataFrame([features], columns=model.feature_names_in_)
    prediction = model.predict(row)[0]
    return PredictionOutput(price_gbp=float(prediction))
