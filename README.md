# Прогноз повышенной волатильности акций Apple (AAPL)

ML-модель как веб-сервис в облаке: данные лежат в PostgreSQL, модель переобучается по расписанию в Airflow, прогнозы отдаёт FastAPI. Всё запускается одной командой `docker compose up -d`.

## Задача и данные

- **Задача:** бинарная классификация. По данным на конец торгового дня предсказать, будет ли завтрашнее движение цены AAPL **необычно большим**.
- **Цель `high_vol`:** `1`, если `|доходность завтра| > 1.5 × σ20`, где σ20 это стандартное отклонение дневных доходностей за последние 20 дней (на конец сегодняшнего дня). Иначе `0`. Порог считается только по прошлому, утечки из будущего нет. Доля класса 1 около 14%.
- **Данные:** дневные цены AAPL с 2015-01-01 по 2025-12-01, источник Yahoo Finance (библиотека `yfinance`, цены скорректированы на сплиты и дивиденды). Признаки и цель рассчитаны скриптом `prepare_data.py`, результат лежит в `db/data.csv` (2 683 строки).
- **10 признаков:** `ret_1d`, `ret_2d`, `ret_5d` (доходности за 1, 2, 5 дней), `vol_5d`, `vol_20d` (волатильность), `abs_ret_1d` (модуль доходности за день), `range_pct` ((High − Low) / Close), `volume_ratio` (объём к среднему за 20 дней), `var95_60d` (историческая VaR 95% за 60 дней), `weekday` (0 = понедельник … 4 = пятница).
- **Модель:** `RandomForestClassifier` (`class_weight="balanced_subsample"`, так как классы несбалансированы).
- **Метрика:** ROC AUC на отложенной выборке. Данные делятся по времени: первые 80% дней обучение, последние 20% тест.

| Метрика (тест) | Значение |
|---|---|
| ROC AUC | **0.674** |
| Recall по классу 1 | 0.413 |

## Архитектура

```
 db/data.csv ──► PostgreSQL 17 ──► Airflow (DAG train_model, @daily) ──► том models/model.joblib
                 (том pgdata)       check_data → train_model → save_model        │
                                                                                 ▼
                                    клиент ──► FastAPI (порт 8000) ◄── читает модель, подхватывает новую сама
```

| Сервис | Образ | Назначение |
|---|---|---|
| `db` | `postgres:17` | таблица `aapl_features`, данные в томе `pgdata`; `db/init.sql` и `data.csv` загружаются при первом запуске |
| `airflow` | `apache/airflow:3.3.2` + scikit-learn | DAG `train_model` переобучает модель каждый день |
| `service` | `almazbissembaiuly/volatility-service:v1.0` | API: `/health`, `/predict`, документация `/docs` |
| `models-init` | `busybox` | разовая выдача прав Airflow на запись в том `models` |

**DAG `train_model`** (`@daily`, `catchup=False`, `retries=1`):
1. `check_data`: строк не меньше `MIN_ROWS` и цель заполнена, иначе задача падает.
2. `train_model`: запускает `training/train.py` (читает данные SQL-запросом из БД, обучает модель, пишет метрику в лог).
3. `save_model`: если ROC AUC ≥ `MIN_ROC_AUC` (0.55), новая модель атомарно заменяет `model.joblib`, иначе остаётся старая и в логе появляется предупреждение.

Сервис проверяет время изменения `model.joblib` при каждом запросе и сам загружает новую версию, перезапуск не нужен. Пока модели нет, `/predict` отвечает `503`.

## Структура репозитория

```
├── README.md
├── docker-compose.yml
├── .env.example          # шаблон настроек (сам .env в Git не попадает)
├── .gitignore
├── prepare_data.py       # разовая подготовка db/data.csv
├── db/                   # init.sql, data.csv
├── training/             # train.py
├── dags/                 # train_model_dag.py
├── airflow/              # Dockerfile (Airflow + scikit-learn)
└── service/              # Dockerfile, pyproject.toml, uv.lock, app/, tests/
```

## Запуск

Нужны Docker и Docker Compose.

```bash
git clone <URL-репозитория> && cd <папка>
cp .env.example .env            # при желании измените пароль БД
docker compose up -d --build
docker compose ps               # все контейнеры должны быть Up
```

1. Откройте Airflow: http://localhost:8080. Логин `admin`, пароль выводится в лог: `docker compose logs airflow | grep "Password for user"`.
2. Запустите DAG `train_model` кнопкой Trigger. Через минуту все три задачи станут зелёными.
3. Проверьте сервис:
   ```bash
   curl http://localhost:8000/health
   ```
   Ожидаемый ответ: `{"status":"ok","model_loaded":true}`.

### Пример запроса

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"ret_1d":-0.012,"ret_2d":-0.018,"ret_5d":0.004,"vol_5d":0.011,"vol_20d":0.014,
       "abs_ret_1d":0.012,"range_pct":0.021,"volume_ratio":1.3,"var95_60d":0.022,"weekday":2}'
```

Ответ (точное значение зависит от переобучения модели):

```json
{"high_vol_proba": 0.4801, "high_vol": false}
```

Некорректные данные возвращают `422`. Например, для `"weekday": 6`:

```json
{"detail":[{"type":"less_than_equal","loc":["body","weekday"],"msg":"Input should be less than or equal to 4","input":6,"ctx":{"le":4}}]}
```

В Windows PowerShell кавычки в `-d` ломают JSON. Сохраните тело запроса в файл `body.json` и отправьте так: `curl.exe -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d "@body.json"`.

### Тесты

```bash
cd service
uv run --group dev pytest -q
```

## Запуск на сервере (Ubuntu VM)

1. Установите Docker: `curl -fsSL https://get.docker.com | sudo sh`, затем `sudo usermod -aG docker $USER` и войдите заново.
2. В firewall облака откройте порты **22** (SSH) и **8000** (API). Порт Airflow 8080 привязан к `127.0.0.1` и снаружи недоступен; на сервере к нему можно подключиться через SSH-туннель: `ssh -L 8080:localhost:8080 user@IP`.
3. Выполните команды из раздела «Запуск», на Linux в `.env` укажите `AIRFLOW_UID=$(id -u)`.
4. Проверка: `curl http://<IP>:8000/health`.

**Публичный адрес:** `http://<IP>:8000/docs` _(заполнить после развёртывания)_

**Образ в Docker Hub:** https://hub.docker.com/r/almazbissembaiuly/volatility-service _(тег `v1.0`)_

## Настройки

Все параметры берутся из `.env` (шаблон в `.env.example`): учётные данные БД, `AIRFLOW_UID`, логин Docker Hub и тег образа, порт сервиса, пороги `MIN_ROWS` и `MIN_ROC_AUC`.

## Развитие проекта

Расширить данные на несколько акций (колонка `ticker`), добавить эндпоинт `/predict/batch`, писать предсказания в PostgreSQL, настроить CI в GitHub Actions.
