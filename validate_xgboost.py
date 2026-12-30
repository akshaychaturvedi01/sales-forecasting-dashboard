import pandas as pd
import numpy as np

from xgboost import XGBRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

df = pd.read_csv("data/processed/m5_ca1_monthly.csv")
df["Date"] = pd.to_datetime(df["Date"])
df = df.sort_values("Date").reset_index(drop=True)

if len(df) < 36:
    raise ValueError("At least 36 monthly observations are needed.")

months = df["Date"].dt.month

df["Lag_1"] = df["Sales"].shift(1)
df["Lag_2"] = df["Sales"].shift(2)
df["Lag_12"] = df["Sales"].shift(12)
df["Average_3"] = df["Sales"].shift(1).rolling(3).mean()
df["Month_sin"] = np.sin(2 * np.pi * months / 12)
df["Month_cos"] = np.cos(2 * np.pi * months / 12)

columns = [
    "Lag_1", "Lag_2", "Lag_12",
    "Average_3", "Month_sin", "Month_cos"
]

results = []

# Test three successive two-month periods
for split in range(len(df) - 12, len(df), 2):
    train = df.iloc[12:split]
    test = df.iloc[split:split + 2]

    X = train[columns]
    y = train["Sales"]

    models = {
        "Linear Regression": LinearRegression(),
        "XGBoost": XGBRegressor(
            n_estimators=200,
            max_depth=3,
            learning_rate=0.05,
            random_state=42,
            n_jobs=2
        )
    }

    for name, model in models.items():
        model.fit(X, y)

        history = df["Sales"].iloc[:split].tolist()
        predictions = []

        for date in test["Date"]:
            month = date.month

            inputs = pd.DataFrame([{
                "Lag_1": history[-1],
                "Lag_2": history[-2],
                "Lag_12": history[-12],
                "Average_3": np.mean(history[-3:]),
                "Month_sin": np.sin(2 * np.pi * month / 12),
                "Month_cos": np.cos(2 * np.pi * month / 12)
            }])

            prediction = max(0.0, float(model.predict(inputs)[0]))
            predictions.append(prediction)
            history.append(prediction)

        mae = mean_absolute_error(test["Sales"], predictions)

        results.append({
            "Period": test["Date"].iloc[0].strftime("%Y-%m"),
            "Model": name,
            "MAE": mae
        })

    # Seasonal baseline uses sales from the same months last year
    seasonal_predictions = df["Sales"].iloc[
        split - 12:split - 10
    ]

    results.append({
        "Period": test["Date"].iloc[0].strftime("%Y-%m"),
        "Model": "Seasonal Baseline",
        "MAE": mean_absolute_error(
            test["Sales"], seasonal_predictions
        )
    })

scores = pd.DataFrame(results)

print("\nResults by period")
print(scores.to_string(index=False))

print("\nAverage MAE")
print(scores.groupby("Model")["MAE"].mean().sort_values())