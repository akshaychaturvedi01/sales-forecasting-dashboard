import pandas as pd

from sklearn.metrics import mean_absolute_error

from src.forecasting import generate_forecast
from src.seasonal import seasonal_forecast


def rolling_validation(df):
    if len(df) < 36:
        raise ValueError("At least 36 monthly rows are required.")

    results = []

    # Test six periods, each covering two months
    for split in range(len(df) - 12, len(df), 2):
        train = df.iloc[:split].copy()
        test = df.iloc[split:split + 2]

        # Linear Regression
        linear = generate_forecast(
            train, "Linear Regression", 2
        )

        # Seasonal Linear Regression
        seasonal = seasonal_forecast(train, 2)

        # Seasonal baseline
        baseline = train["Sales"].iloc[-12:-10]

        predictions = {
            "Linear Regression": linear["Forecast"],
            "Seasonal Linear Regression": seasonal["Forecast"],
            "Seasonal Baseline": baseline
        }

        for name, values in predictions.items():
            mae = mean_absolute_error(test["Sales"], values)

            results.append({
                "Period": test["Date"].iloc[0].strftime("%Y-%m"),
                "Model": name,
                "MAE": mae
            })

    return pd.DataFrame(results)