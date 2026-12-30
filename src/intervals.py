import numpy as np
import pandas as pd

from src.seasonal import seasonal_forecast


def forecast_intervals(df, forecast, months):
    min_training = 24
    folds = 3

    if len(df) < min_training + folds * months:
        raise ValueError("Not enough history for interval estimation.")

    errors = []

    # Test forecasts on three historical periods
    for split in range(
        len(df) - folds * months,
        len(df),
        months
    ):
        train = df.iloc[:split]
        test = df.iloc[split:split + months]

        predictions = seasonal_forecast(train, months)

        absolute_errors = np.abs(
            test["Sales"].to_numpy()
            - predictions["Forecast"].to_numpy()
        )

        errors.extend(absolute_errors)

    # Estimate a range from historical errors
    margin = float(np.quantile(errors, 0.90))

    result = forecast.copy()

    result["Lower"] = (
        result["Forecast"] - margin
    ).clip(lower=0)

    result["Upper"] = result["Forecast"] + margin

    return result