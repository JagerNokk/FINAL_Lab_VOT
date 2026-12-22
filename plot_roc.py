"""plot_roc.py: ROC-кривая модели на тестовой части данных (последние 20% дней).

Берёт db/data.csv, делает то же разбиение по времени и ту же модель, что training/train.py,
и сохраняет картинку roc_curve.png. Запуск из корня проекта:
    uv run --with pandas --with scikit-learn==1.9.1 --with matplotlib python plot_roc.py
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, roc_curve

FEATURES = [
    "ret_1d", "ret_2d", "ret_5d", "vol_5d", "vol_20d",
    "abs_ret_1d", "range_pct", "volume_ratio", "var95_60d", "weekday",
]
TARGET = "high_vol"
TEST_SHARE = 0.2

df = pd.read_csv("db/data.csv", parse_dates=["trade_date"]).sort_values("trade_date")
split = int(len(df) * (1 - TEST_SHARE))
train, test = df.iloc[:split], df.iloc[split:]

model = RandomForestClassifier(
    n_estimators=200, min_samples_leaf=20,
    class_weight="balanced_subsample", n_jobs=-1, random_state=42,
).fit(train[FEATURES], train[TARGET])

proba = model.predict_proba(test[FEATURES])[:, 1]
auc = roc_auc_score(test[TARGET], proba)
fpr, tpr, _ = roc_curve(test[TARGET], proba)

fig, ax = plt.subplots(figsize=(5.5, 5.5), dpi=150)
ax.plot(fpr, tpr, lw=2, label=f"Random Forest (AUC = {auc:.3f})")
ax.plot([0, 1], [0, 1], "--", color="gray", label="Случайное угадывание (AUC = 0,5)")
ax.set_xlabel("Доля ложных тревог (FPR)")
ax.set_ylabel("Доля найденных дней с высокой волатильностью (TPR)")
ax.set_title("ROC-кривая: AAPL, тестовая выборка")
ax.legend(loc="lower right")
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("roc_curve.png")
print(f"ROC AUC = {auc:.3f}, тест: {len(test)} дней. Сохранено: roc_curve.png")
