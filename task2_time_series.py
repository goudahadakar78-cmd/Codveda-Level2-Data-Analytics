"""
Task 2: Time Series Analysis
Run from this folder: python task2_time_series.py
"""
import os
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.seasonal import seasonal_decompose

DATA_FILE = "datasets/time_series_sample.csv"
DATE_COL = "Date"
VALUE_COL = "Value"
OUT = "outputs"
os.makedirs(OUT, exist_ok=True)

df = pd.read_csv(DATA_FILE, parse_dates=[DATE_COL])
df = df.sort_values(DATE_COL).set_index(DATE_COL)
series = df[VALUE_COL].asfreq("MS")
series = series.interpolate()

# Moving average
df["Moving_Average_3M"] = series.rolling(window=3).mean()

plt.figure(figsize=(10, 5))
plt.plot(series.index, series.values, label="Original")
plt.plot(df.index, df["Moving_Average_3M"], label="3-month moving average")
plt.title("Time Series and Moving Average")
plt.xlabel("Date")
plt.ylabel(VALUE_COL)
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUT, "task2_moving_average.png"), dpi=300)
plt.show()

# Decompose trend, seasonality and residual components
decomposition = seasonal_decompose(series, model="additive", period=12)
fig = decomposition.plot()
fig.set_size_inches(10, 7)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "task2_decomposition.png"), dpi=300)
plt.show()

print("Time Series Analysis")
print("--------------------")
print("Rows:", len(df))
print("First date:", series.index.min().date())
print("Last date:", series.index.max().date())
print("Average value:", round(series.mean(), 2))
print("The decomposition chart displays trend, seasonal and residual components.")
