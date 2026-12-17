"""dags/train_model_dag.py: ежедневное переобучение модели (Airflow 3).

check_data >> train_model >> save_model

Настройки берутся из переменных окружения контейнера Airflow:
    DATABASE_URL  адрес БД с данными (SQLAlchemy)
    MODEL_DIR     папка общего тома с моделями (по умолчанию /models)
    TRAIN_SCRIPT  путь к train.py внутри контейнера
    MIN_ROWS      минимум строк в таблице (по умолчанию 1000)
    MIN_ROC_AUC   минимальная метрика для замены модели (по умолчанию 0.55)
"""
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from airflow.providers.standard.operators.python import PythonOperator
from airflow.sdk import DAG
from sqlalchemy import create_engine, text


def check_data() -> None:
    """Проверка данных: достаточно строк и целевая переменная заполнена, иначе задача падает."""
    min_rows = int(os.getenv("MIN_ROWS", "1000"))
    engine = create_engine(os.environ["DATABASE_URL"])
    with engine.connect() as conn:
        rows, filled = conn.execute(
            text("SELECT COUNT(*), COUNT(high_vol) FROM aapl_features")
        ).one()
    print(f"Строк в aapl_features: {rows}, с заполненной целью: {filled}")
    if rows < min_rows:
        raise ValueError(f"Мало данных: {rows} строк, нужно не меньше {min_rows}")
    if filled < rows:
        raise ValueError(f"Цель high_vol не заполнена в {rows - filled} строках")


def train_model() -> None:
    """Запуск train.py: он читает данные из БД и сохраняет model_new.joblib и metrics_new.json."""
    script = os.getenv("TRAIN_SCRIPT", "/opt/airflow/training/train.py")
    result = subprocess.run([sys.executable, script], capture_output=True, text=True)
    print(result.stdout)  # здесь же видна метрика
    if result.returncode != 0:
        print(result.stderr)
        raise RuntimeError(f"train.py завершился с кодом {result.returncode}")


def save_model() -> None:
    """Если метрика не хуже порога, новая модель заменяет рабочую, иначе остаётся старая."""
    model_dir = Path(os.getenv("MODEL_DIR", "/models"))
    threshold = float(os.getenv("MIN_ROC_AUC", "0.55"))
    metrics = json.loads((model_dir / "metrics_new.json").read_text())
    roc_auc = metrics["roc_auc"]

    if roc_auc >= threshold:
        # os.replace атомарна: сервис никогда не увидит наполовину записанный файл
        os.replace(model_dir / "model_new.joblib", model_dir / "model.joblib")
        os.replace(model_dir / "metrics_new.json", model_dir / "metrics.json")
        print(f"Модель обновлена: ROC AUC={roc_auc:.3f} >= {threshold}")
    else:
        print(
            f"ПРЕДУПРЕЖДЕНИЕ: ROC AUC={roc_auc:.3f} < {threshold}, "
            f"рабочая модель model.joblib не заменена"
        )


with DAG(
    dag_id="train_model",
    start_date=datetime(2026, 12, 1),
    schedule="@daily",
    catchup=False,
    default_args={"retries": 1},
) as dag:
    check = PythonOperator(task_id="check_data", python_callable=check_data)
    train = PythonOperator(task_id="train_model", python_callable=train_model)
    save = PythonOperator(task_id="save_model", python_callable=save_model)

    check >> train >> save
