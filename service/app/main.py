"""service/app/main.py: API прогноза повышенной волатильности AAPL на следующий день.

Модель лежит в общем томе (MODEL_PATH). Её переобучает Airflow и заменяет файл целиком.
Сервис проверяет время изменения файла при каждом запросе и сам подгружает новую версию,
перезапуск контейнера не нужен.
"""
import logging
import os
import threading
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException

from app.schemas import PredictRequest, PredictResponse

logger = logging.getLogger("volatility-service")

app = FastAPI(
    title="AAPL volatility service",
    description="Вероятность того, что завтра движение цены Apple будет заметно больше "
    "обычного для последних 20 дней (|доходность| > 1.5 * sigma20).",
    version="1.0.0",
)

_lock = threading.Lock()
_cache: dict = {"mtime": None, "bundle": None}


def model_path() -> Path:
    return Path(os.getenv("MODEL_PATH", "models/model.joblib"))


def get_bundle() -> dict:
    """Возвращает {'model', 'features'}; перечитывает файл, если он изменился."""
    path = model_path()
    try:
        mtime = path.stat().st_mtime_ns
    except FileNotFoundError:
        raise HTTPException(
            status_code=503,
            detail="Модель ещё не обучена: запустите DAG train_model в Airflow.",
        )
    with _lock:
        if _cache["mtime"] != mtime:
            _cache["bundle"] = joblib.load(path)
            _cache["mtime"] = mtime
            logger.info("Загружена модель %s (mtime=%s)", path, mtime)
        return _cache["bundle"]


@app.get("/health")
def health() -> dict:
    """Сервис жив; показывает, есть ли модель."""
    return {"status": "ok", "model_loaded": model_path().exists()}


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest) -> PredictResponse:
    bundle = get_bundle()
    row = pd.DataFrame([request.model_dump()])[bundle["features"]]
    proba = float(bundle["model"].predict_proba(row)[0, 1])
    return PredictResponse(high_vol_proba=round(proba, 4), high_vol=proba >= 0.5)
