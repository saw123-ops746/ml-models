"""Linear Regression demo: study hours -> exam marks (ILLUSTRATIVE example data).

Run from the project root:  python python/linear_regression_demo.py
Requires: pandas, numpy, matplotlib, scikit-learn
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # draw to files, no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

OUT = Path(__file__).resolve().parent.parent / "assets" / "charts"
OUT.mkdir(parents=True, exist_ok=True)
BLUE, RED = "#1f5fbf", "#c0392b"

# 1. Illustrative dataset (made up for teaching, NOT real research data)
data = pd.DataFrame({
    "hours": [1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5, 5.5, 6, 6.5, 7, 7.5, 8, 8.5, 9, 9.5, 10, 10.5],
    "marks": [35, 41, 40, 48, 47, 55, 52, 60, 58, 64, 66, 65, 72, 71, 78, 76, 83, 80, 88, 86],
})

# 2. Inspect
print(data.head())
print(data.describe().round(2))

# 3. Features (2-D) and target (1-D)
X = data[["hours"]]
y = data["marks"]

# 4. Split BEFORE fitting, so test rows stay unseen
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

# 5-6. Create and fit on training data only
model = LinearRegression()
model.fit(X_train, y_train)

# 7. Predict on unseen test data
y_pred = model.predict(X_test)

# 8. Metrics
mse = mean_squared_error(y_test, y_pred)
rmse = float(np.sqrt(mse))
r2 = r2_score(y_test, y_pred)

# 9. Parameters
b0, b1 = float(model.intercept_), float(model.coef_[0])
print(f"Intercept b0 = {b0:.3f}\nCoefficient b1 = {b1:.3f}")
print(f"MSE = {mse:.3f}\nRMSE = {rmse:.3f}\nR2 = {r2:.3f}")

# 10. Plot: use an ordered grid of x-values so the line is drawn left to right
grid = pd.DataFrame({"hours": np.linspace(data.hours.min(), data.hours.max(), 100)})
fig, ax = plt.subplots(figsize=(7, 4.5), dpi=150)
ax.scatter(X_train, y_train, color=BLUE, label="Training data", zorder=3)
ax.scatter(X_test, y_test, color=RED, marker="s", label="Test data", zorder=3)
ax.plot(grid["hours"], model.predict(grid), color="#222", lw=2, label="Fitted line")
ax.set(xlabel="Study hours per day (example data)", ylabel="Exam marks (out of 100)",
       title="Line fitted on training data, checked on test data")
ax.grid(alpha=.3); ax.legend()
fig.tight_layout(); fig.savefig(OUT / "train_test_fit.png"); plt.close(fig)

# Extra chart: residuals on the full-data fit (for teaching Section 4)
full = LinearRegression().fit(X, y)
pred_all = full.predict(X)
fig, ax = plt.subplots(figsize=(7, 4.5), dpi=150)
ax.scatter(X, y, color=BLUE, label="Actual value", zorder=3)
ax.plot(grid["hours"], full.predict(grid), color="#222", lw=2, label="Regression line")
ax.vlines(data.hours, y, pred_all, color=RED, lw=1.2, label="Residual")
ax.set(xlabel="Study hours per day (example data)", ylabel="Exam marks (out of 100)",
       title="Residuals: gaps between actual and predicted values")
ax.grid(alpha=.3); ax.legend()
fig.tight_layout(); fig.savefig(OUT / "residuals.png"); plt.close(fig)

# Save numbers so the article can be checked against the code
with open(OUT / "results.json", "w") as f:
    json.dump({"b0": b0, "b1": b1, "mse": mse, "rmse": rmse, "r2": r2,
               "full_b0": float(full.intercept_), "full_b1": float(full.coef_[0]),
               "n_train": len(X_train), "n_test": len(X_test)}, f, indent=2)
