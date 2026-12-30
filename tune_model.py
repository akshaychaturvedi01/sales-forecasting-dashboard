from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

from src.forecasting import create_features, forecast_sales


# 1. Load sales data
csv_path = Path(__file__).resolve().parent / "sales.csv"

df = pd.read_csv(csv_path)
df["Date"] = pd.to_datetime(df["Date"])
df["Sales"] = pd.to_numeric(df["Sales"])

df = df.sort_values("Date").reset_index(drop=True)

if len(df) < 8:
    raise ValueError("Please provide at least 8 monthly rows.")

# 2. Reserve the final two months for testing
development = df.iloc[:-2]
final_test = df.iloc[-2:]


# 3. Define settings to experiment with
settings = [
    {"max_depth": 2, "min_samples_leaf": 1},
    {"max_depth": 4, "min_samples_leaf": 1},
    {"max_depth": None, "min_samples_leaf": 2}
]

results = []


# 4. Evaluate each setting across historical periods
for params in settings:
    errors = []

    for split in range(4, len(development) - 1, 2):
        train = development.iloc[:split]
        validation = development.iloc[split:split + 2]

        features = create_features(train)

        X = features[
            ["Previous_Sales", "Previous_2_Sales"]
        ]
        y = features["Sales"]

        model = RandomForestRegressor(
            n_estimators=100,
            random_state=42,
            **params
        )

        model.fit(X, y)

        predictions = forecast_sales(
            model,
            train["Sales"].tolist(),
            2
        )

        mae = mean_absolute_error(
            validation["Sales"], predictions
        )

        errors.append(mae)

    results.append({
        "Settings": params,
        "Validation MAE": sum(errors) / len(errors)
    })


# 5. Find the best settings
scores = pd.DataFrame(results)
scores = scores.sort_values("Validation MAE")

print("Tuning results")
print(scores.to_string(index=False))

best_params = scores.iloc[0]["Settings"]
print("\nBest settings:", best_params)


# 6. Train using the best settings
features = create_features(development)

X = features[["Previous_Sales", "Previous_2_Sales"]]
y = features["Sales"]

best_model = RandomForestRegressor(
    n_estimators=100,
    random_state=42,
    **best_params
)

best_model.fit(X, y)


# 7. Evaluate on the reserved final test period
predictions = forecast_sales(
    best_model,
    development["Sales"].tolist(),
    2
)

final_mae = mean_absolute_error(
    final_test["Sales"], predictions
)

print(f"\nFinal Test MAE: {final_mae:.2f}")