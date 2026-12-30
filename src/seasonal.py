import numpy as np
import pandas as pd

from sklearn.linear_model import LinearRegression


def create_input(history, date):
    month = date.month

    return pd.DataFrame([{
        "Lag_1": history[-1],
        "Lag_2": history[-2],
        "Lag_12": history[-12],
        "Average_3": np.mean(history[-3:]),
        "Month_sin": np.sin(2 * np.pi * month / 12),
        "Month_cos": np.cos(2 * np.pi * month / 12)
    }])


def seasonal_forecast(df, months):
    if len(df) < 24:
        raise ValueError("At least 24 months are required.")

    sales = df["Sales"].tolist()

    # Prepare training examples
    rows = []
    targets = []

    for i in range(12, len(df)):
        row = create_input(
            sales[:i],
            df["Date"].iloc[i]
        )

        rows.append(row)
        targets.append(sales[i])

    X = pd.concat(rows, ignore_index=True)

    # Train the model
    model = LinearRegression()
    model.fit(X, targets)

    # Create future dates
    last_month = df["Date"].iloc[-1].to_period("M")

    dates = pd.period_range(
        start=last_month + 1,
        periods=months,
        freq="M"
    ).to_timestamp()

    # Predict future sales
    history = sales.copy()
    predictions = []

    for date in dates:
        inputs = create_input(history, date)

        prediction = max(
            0.0, float(model.predict(inputs)[0])
        )

        predictions.append(prediction)
        history.append(prediction)

    return pd.DataFrame({
        "Date": dates,
        "Forecast": predictions
    })
def explain_seasonal_model(df):
    if len(df) < 24:
        raise ValueError("At least 24 months are required.")

    sales = df["Sales"].tolist()

    rows = []
    targets = []

    for i in range(12, len(df)):
        inputs = create_input(
            sales[:i],
            df["Date"].iloc[i]
        )

        rows.append(inputs)
        targets.append(sales[i])

    X = pd.concat(rows, ignore_index=True)

    model = LinearRegression()
    model.fit(X, targets)

    coefficients = pd.DataFrame({
        "Feature": X.columns,
        "Coefficient": model.coef_
    })

    return coefficients