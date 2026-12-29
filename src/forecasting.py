import pandas as pd

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error


def create_features(df):
    features = df.copy()

    features["Previous_Sales"] = features["Sales"].shift(1)
    features["Previous_2_Sales"] = features["Sales"].shift(2)

    return features.dropna(
        subset=["Previous_Sales", "Previous_2_Sales"]
    )


def create_models():
    return {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=100,
            random_state=42
        )
    }


def forecast_sales(model, history, periods):
    history = list(history)
    predictions = []

    for _ in range(periods):
        inputs = pd.DataFrame({
            "Previous_Sales": [history[-1]],
            "Previous_2_Sales": [history[-2]]
        })

        prediction = max(0.0, float(model.predict(inputs)[0]))

        predictions.append(prediction)
        history.append(prediction)

    return predictions


def evaluate_models(df):
    features = create_features(df)

    X = features[["Previous_Sales", "Previous_2_Sales"]]
    y = features["Sales"]

    models = create_models()
    scores = []

    for name, model in models.items():
        model.fit(X.iloc[:-2], y.iloc[:-2])

        predictions = forecast_sales(
            model,
            df["Sales"].iloc[:-2].tolist(),
            2
        )

        mae = mean_absolute_error(
            df["Sales"].iloc[-2:],
            predictions
        )

        scores.append({"Model": name, "MAE": mae})

    return pd.DataFrame(scores)


def generate_forecast(df, model_name, months):
    features = create_features(df)

    X = features[["Previous_Sales", "Previous_2_Sales"]]
    y = features["Sales"]

    model = create_models()[model_name]
    model.fit(X, y)

    predictions = forecast_sales(
        model, df["Sales"].tolist(), months
    )

    last_month = df["Date"].iloc[-1].to_period("M")

    future_dates = pd.period_range(
        start=last_month + 1,
        periods=months,
        freq="M"
    ).to_timestamp()

    return pd.DataFrame({
        "Date": future_dates,
        "Forecast": predictions
    })