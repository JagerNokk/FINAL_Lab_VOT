# airflow/Dockerfile: образ Airflow из ЛР 10 + пакеты для train.py
# версия scikit-learn такая же, как в service/pyproject.toml: иначе модель может не загрузиться
FROM apache/airflow:3.3.2

RUN pip install --no-cache-dir scikit-learn==1.9.1 pandas joblib
