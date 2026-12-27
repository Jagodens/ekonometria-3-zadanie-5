import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

months = np.arange(1, 13)
values = np.array(
    [240, 350, 230, 260, 280, 320, 220, 310, 240, 310, 240, 230], dtype=float
)

# 1. Średnia krocząca 3-miesięczna (MA-3)
ma3_forecast = np.full(12, np.nan)
for i in range(3, 12):
  ma3_forecast[i] = values[i - 3 : i].mean()

ma3_err = values - ma3_forecast
ma3_sq_err = ma3_err**2
mse_ma3 = np.nanmean(ma3_sq_err)
ma3_next = values[9:12].mean()

# 2. Wygładzanie wykładnicze (alpha = 0.2)
alpha = 0.2
es_forecast = np.full(12, np.nan)
es_forecast[1] = values[0]  # V_pred^2 = V_1
for i in range(2, 12):
  es_forecast[i] = alpha * values[i - 1] + (1 - alpha) * es_forecast[i - 1]

es_err = values - es_forecast
es_sq_err = es_err**2
mse_es = np.nanmean(es_sq_err)
es_next = alpha * values[11] + (1 - alpha) * es_forecast[11]

df = pd.DataFrame({
    "Miesiac": months,
    "Wartosc": values,
    "MA3_Prognoza": np.round(ma3_forecast, 2),
    "MA3_Blad": np.round(ma3_err, 2),
    "MA3_Blad2": np.round(ma3_sq_err, 2),
    "ES_Prognoza": np.round(es_forecast, 2),
    "ES_Blad": np.round(es_err, 2),
    "ES_Blad2": np.round(es_sq_err, 2),
})

print(df.to_string(index=False))
print(f"\nMA-3: MSE = {mse_ma3:.2f}, Prognoza na msc 13 = {ma3_next:.2f}")
print(f"ES(0.2): MSE = {mse_es:.2f}, Prognoza na msc 13 = {es_next:.2f}")

# Wykres szeregu czasowego i prognoz
plt.figure(figsize=(10, 5.5))
plt.plot(
    months,
    values,
    marker="o",
    color="#1f77b4",
    linewidth=2,
    label="Wartości rzeczywiste (mln $)",
)
plt.plot(
    months,
    ma3_forecast,
    marker="s",
    color="#ff7f0e",
    linestyle="--",
    linewidth=1.8,
    label=f"Średnia krocząca k=3 (MSE = {mse_ma3:.2f})",
)
plt.plot(
    months,
    es_forecast,
    marker="^",
    color="#2ca02c",
    linestyle="-.",
    linewidth=1.8,
    label=f"Wygładzanie wykładnicze α=0,2 (MSE = {mse_es:.2f})",
)

plt.title("Zadanie 5: Wartość kontraktów budowlanych w Alabamie (12 miesięcy)")
plt.xlabel("Miesiąc")
plt.ylabel("Wartość kontraktów (mln $)")
plt.xticks(months)
plt.grid(True, linestyle=":", alpha=0.6)
plt.legend(loc="best")
plt.tight_layout()
plt.show()