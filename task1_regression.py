"""
Task 1: Regression Analysis
Run from this folder: python task1_regression.py
"""
import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

DATA_FILE = "datasets/regression_sample.csv"
FEATURE = "Study_Hours"
TARGET = "Exam_Score"
OUT = "outputs"
os.makedirs(OUT, exist_ok=True)

df = pd.read_csv(DATA_FILE)
X = df[[FEATURE]]
y = df[TARGET]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
model = LinearRegression()
model.fit(X_train, y_train)
predictions = model.predict(X_test)

print("Regression Analysis")
print("-------------------")
print(f"Training rows: {len(X_train)}")
print(f"Testing rows: {len(X_test)}")
print(f"Intercept: {model.intercept_:.3f}")
print(f"Coefficient: {model.coef_[0]:.3f}")
print(f"R-squared: {r2_score(y_test, predictions):.3f}")
print(f"Mean Squared Error: {mean_squared_error(y_test, predictions):.3f}")

plt.figure(figsize=(8, 5))
plt.scatter(X_test[FEATURE], y_test, label="Actual")
plt.scatter(X_test[FEATURE], predictions, label="Predicted")
order = X_test[FEATURE].argsort()
plt.plot(X_test[FEATURE].iloc[order], predictions[order], label="Regression line")
plt.xlabel(FEATURE)
plt.ylabel(TARGET)
plt.title("Linear Regression: Actual vs Predicted")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUT, "task1_regression.png"), dpi=300)
plt.show()
