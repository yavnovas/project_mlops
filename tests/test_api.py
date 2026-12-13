import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app import app


@pytest.fixture
def client(monkeypatch, model_file):
    monkeypatch.setenv("MODEL_PATH", str(model_file))
    with TestClient(app) as test_client:
        yield test_client


@pytest.mark.parametrize(
    "payload",
    [
        {"accommodates": 2, "room_type": "Private room"},
        {"room_type": "Unseen category"},
    ],
)
def test_predict_returns_pipeline_price(client, fitted_pipeline, payload):
    row = pd.DataFrame([payload], columns=fitted_pipeline.feature_names_in_)
    expected = fitted_pipeline.predict(row)[0]

    response = client.post("/predict", json=payload)

    assert response.status_code == 200
    assert response.json() == {"price_gbp": pytest.approx(expected)}


@pytest.mark.parametrize(
    "payload",
    [{}, {"accommodates": "many"}, {"accommodates": 2, "unknown_field": 1}],
)
def test_predict_rejects_invalid_input(client, payload):
    response = client.post("/predict", json=payload)

    assert response.status_code == 422
