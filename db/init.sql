-- db/init.sql
-- Выполняется контейнером PostgreSQL один раз, при первом запуске (пока том пустой).
-- Для этого папка ./db монтируется в /docker-entrypoint-initdb.d (см. docker-compose.yml).

CREATE TABLE IF NOT EXISTS aapl_features (
    trade_date    DATE PRIMARY KEY,
    ret_1d        DOUBLE PRECISION NOT NULL,
    ret_2d        DOUBLE PRECISION NOT NULL,
    ret_5d        DOUBLE PRECISION NOT NULL,
    vol_5d        DOUBLE PRECISION NOT NULL,
    vol_20d       DOUBLE PRECISION NOT NULL,
    abs_ret_1d    DOUBLE PRECISION NOT NULL,
    range_pct     DOUBLE PRECISION NOT NULL,
    volume_ratio  DOUBLE PRECISION NOT NULL,
    var95_60d     DOUBLE PRECISION NOT NULL,
    weekday       SMALLINT NOT NULL CHECK (weekday BETWEEN 0 AND 4),
    high_vol      SMALLINT NOT NULL CHECK (high_vol IN (0, 1))
);

-- порядок колонок совпадает с db/data.csv
COPY aapl_features
FROM '/docker-entrypoint-initdb.d/data.csv'
WITH (FORMAT csv, HEADER true);
