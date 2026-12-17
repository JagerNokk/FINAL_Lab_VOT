"""service/app/schemas.py: контракт API (Pydantic v2)."""
from pydantic import BaseModel, ConfigDict, Field


class PredictRequest(BaseModel):
    """Признаки на конец торгового дня t. Ответ: будет ли завтра повышенная волатильность."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "ret_1d": -0.012,
                "ret_2d": -0.018,
                "ret_5d": 0.004,
                "vol_5d": 0.011,
                "vol_20d": 0.014,
                "abs_ret_1d": 0.012,
                "range_pct": 0.021,
                "volume_ratio": 1.3,
                "var95_60d": 0.022,
                "weekday": 2,
            }
        }
    )

    ret_1d: float = Field(ge=-0.5, le=0.5, description="доходность за 1 день")
    ret_2d: float = Field(ge=-0.7, le=0.7, description="доходность за 2 дня")
    ret_5d: float = Field(ge=-0.9, le=0.9, description="доходность за 5 дней")
    vol_5d: float = Field(ge=0, le=0.5, description="стд. отклонение доходностей за 5 дней")
    vol_20d: float = Field(ge=0, le=0.5, description="стд. отклонение доходностей за 20 дней")
    abs_ret_1d: float = Field(ge=0, le=0.5, description="модуль доходности за сегодня")
    range_pct: float = Field(ge=0, le=1, description="(High - Low) / Close")
    volume_ratio: float = Field(gt=0, le=50, description="объём / средний объём за 20 дней")
    var95_60d: float = Field(ge=0, le=0.5, description="историческая VaR 95% за 60 дней (потеря > 0)")
    weekday: int = Field(ge=0, le=4, description="день недели: 0 = понедельник ... 4 = пятница")


class PredictResponse(BaseModel):
    high_vol_proba: float = Field(ge=0, le=1, description="вероятность повышенной волатильности завтра")
    high_vol: bool = Field(description="True, если вероятность выше порога 0.5")
