import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

import app.main as main

client = TestClient(main.app)


def readings(n=24):
    return [{"timestamp": t.isoformat(), "pm2_5": 50, "pm10": 80, "carbon_monoxide": 900,
             "nitrogen_dioxide": 30, "sulphur_dioxide": 12, "ozone": 70}
            for t in pd.date_range("2026-01-01", periods=n, freq="h")]


def post(city="Lahore", rows=None):
    return client.post("/api/predict", json={"city": city, "readings": readings() if rows is None else rows})


def test_model_loads():
    assert client.get("/api/health").json()["hidden_size"] == 128


def test_valid_prediction():
    r = post()
    assert r.status_code == 200 and np.isfinite(r.json()["prediction"])


def test_invalid_inputs():
    negative = readings()
    negative[0]["pm2_5"] = -1
    for r in (post("Paris"), post(rows=readings(5)), post(rows=[]), post(rows=negative)):
        assert r.status_code == 422
    assert client.post("/api/predict", json={}).status_code == 422
    assert client.get("/api/forecast/Paris").status_code == 404


def test_end_to_end_forecast(monkeypatch):
    df = pd.DataFrame(readings(72))
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    monkeypatch.setattr(main, "fetch_history", lambda city: df)
    j = client.get("/api/forecast/lahore").json()
    assert len(j["history"]) == 24 and len(j["backtest"]) == 24
