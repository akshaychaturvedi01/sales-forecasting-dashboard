import pandas as pd

from sklearn.metrics import mean_absolute_error

from src.forecasting import (
    create_features,
    create_models,
    forecast_sales
)

# 1. Load historical sales
df = pd.read_csv("sales.csv")
df["Date"] = pd.to_datetime(df["Date"])
df["Sales"] = pd.to_numeric(df["Sales"])
df = df.sort_values("Date").reset_index(drop=True)

# 2. Set validation settings
minimum_training_months = 4
forecast_months = 2

results = []

# 3. Evaluate at different points in time
for split in range(
    minimum_training_months,
    len(df) - forecast_months + 1,
    forecast_months
):
    train = df.iloc[:split].copy()
    test = df.iloc[split:split + forecast_months]

    features = create_features(train)

    X_train = features[
        ["Previous_Sales", "Previous_2_Sales"]
    ]
    y_train = features["Sales"]

    # 4. Train and evaluate each model
    for name, model in create_models().items():
        model.fit(X_train, y_train)

        predictions = forecast_sales(
            model,
            train["Sales"].tolist(),
            forecast_months
        )

        mae = mean_absolute_error(
            test["Sales"], predictions
        )

        results.append({
            "Training Months": len(train),
            "Model": name,
            "MAE": mae
        })

# 5. Display results
if not results:
    print("Please provide at least 6 monthly rows.")
else:
    scores = pd.DataFrame(results)
    print(scores.to_string(index=False))

    print("\nAverage MAE by model")
    print(scores.groupby("Model")["MAE"].mean())