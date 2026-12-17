"""training/train.py: обучение модели по данным из PostgreSQL.

Читает таблицу aapl_features SQL-запросом, делит выборку по времени (последние 20% дней идут
в тест), считает ROC AUC и recall по классу 1, сохраняет модель и метрики во временные файлы
model_new.joblib и metrics_new.json. Заменой рабочего model.joblib занимается задача
save_model в DAG.

Настройки берутся из переменных окружения:
    DATABASE_URL  адрес БД (SQLAlchemy), например
                  postgresql+psycopg2://user:password@db:5432/risk
    MODEL_DIR     папка общего тома для моделей (по умолчанию ./models)
"""
import json
import os
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import recall_score, roc_auc_score
from sqlalchemy import create_engine

FEATURES = [
    "ret_1d", "ret_2d", "ret_5d", "vol_5d", "vol_20d",
    "abs_ret_1d", "range_pct", "volume_ratio", "var95_60d", "weekday",
]
TARGET = "high_vol"
TEST_SHARE = 0.2

QUERY = f"SELECT trade_date, {', '.join(FEATURES)}, {TARGET} FROM aapl_features ORDER BY trade_date"


def make_model() -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=200,
        min_samples_leaf=20,
        class_weight="balanced_subsample",  # классов 1 всего ~14%
        n_jobs=-1,
        random_state=42,
    )


def main() -> None:
    database_url = os.environ["DATABASE_URL"]
    model_dir = Path(os.getenv("MODEL_DIR", "models"))
    model_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_sql(QUERY, create_engine(database_url))
    print(f"Прочитано из БД: {len(df)} строк")

    # разбиение по времени: тест строго позже обучения
    split = int(len(df) * (1 - TEST_SHARE))
    train, test = df.iloc[:split], df.iloc[split:]

    model = make_model().fit(train[FEATURES], train[TARGET])
    proba = model.predict_proba(test[FEATURES])[:, 1]
    roc_auc = roc_auc_score(test[TARGET], proba)
    recall_1 = recall_score(test[TARGET], proba >= 0.5)
    print(f"ROC AUC={roc_auc:.3f} recall(класс 1)={recall_1:.3f} "
          f"train={len(train)} test={len(test)} доля 1 в тесте={test[TARGET].mean():.1%}")

    # для сервиса переобучаем на всех данных; метрика выше посчитана на отложенном тесте
    final_model = make_model().fit(df[FEATURES], df[TARGET])
    joblib.dump({"model": final_model, "features": FEATURES}, model_dir / "model_new.joblib")
    (model_dir / "metrics_new.json").write_text(
        json.dumps({"roc_auc": roc_auc, "recall_1": recall_1, "rows": len(df)}, indent=2)
    )
    print(f"Сохранено: {model_dir / 'model_new.joblib'}")


if __name__ == "__main__":
    main()
