"""Тесты API. Для них обучается крошечная модель на случайных данных, БД и Airflow не нужны."""
import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.ensemble import RandomForestClassifier

import app.main as main

FEATURES = [
    "ret_1d", "ret_2d", "ret_5d", "vol_5d", "vol_20d",
    "abs_ret_1d", "range_pct", "volume_ratio", "var95_60d", "weekday",
]
VALID = {
    "ret_1d": -0.012, "ret_2d": -0.018, "ret_5d": 0.004, "vol_5d": 0.011, "vol_20d": 0.014,
    "abs_ret_1d": 0.012, "range_pct": 0.021, "volume_ratio": 1.3, "var95_60d": 0.022, "weekday": 2,
}


@pytest.fixture
def client(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.random((200, len(FEATURES))), columns=FEATURES)
    y = (X["ret_1d"] > 0.7).astype(int)
    model = RandomForestClassifier(n_estimators=10, random_state=0).fit(X, y)
    path = tmp_path / "model.joblib"
    joblib.dump({"model": model, "features": FEATURES}, path)
    monkeypatch.setenv("MODEL_PATH", str(path))
    main._cache.update(mtime=None, bundle=None)
    return TestClient(main.app)


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "model_loaded": True}


def test_predict_ok(client):
    r = client.post("/predict", json=VALID)
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["high_vol_proba"] <= 1
    assert isinstance(body["high_vol"], bool)


def test_predict_invalid_returns_422(client):
    bad_weekday = {**VALID, "weekday": 6}
    missing_field = {k: v for k, v in VALID.items() if k != "vol_20d"}
    assert client.post("/predict", json=bad_weekday).status_code == 422
    assert client.post("/predict", json=missing_field).status_code == 422


def test_predict_without_model_returns_503(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "missing.joblib"))
    main._cache.update(mtime=None, bundle=None)
    r = TestClient(main.app).post("/predict", json=VALID)
    assert r.status_code == 503


def test_new_model_is_picked_up_without_restart(client, tmp_path):
    """Airflow заменяет model.joblib: сервис должен начать отвечать новой моделью сам."""
    import os

    before = client.post("/predict", json=VALID).json()["high_vol_proba"]

    X = pd.DataFrame(np.random.default_rng(1).random((50, len(FEATURES))), columns=FEATURES)
    y_flipped = (X["ret_1d"] <= 0.7).astype(int)  # метки наоборот: прогноз должен измениться
    flipped = RandomForestClassifier(n_estimators=10, random_state=0).fit(X, y_flipped)
    new_file = tmp_path / "model_new.joblib"
    joblib.dump({"model": flipped, "features": FEATURES}, new_file)
    os.replace(new_file, tmp_path / "model.joblib")  # так делает save_model в DAG

    after = client.post("/predict", json=VALID).json()["high_vol_proba"]
    assert before != after
