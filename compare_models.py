import pandas as pd
import numpy as np

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

# 1. Load sales data
df = pd.read_csv("sales.csv")

df["Date"] = pd.to_datetime(df["Date"])
df = df.sort_values("Date").reset_index(drop=True)

# 2. Create features
df["Previous_Sales"] = df["Sales"].shift(1)
df["Previous_2_Sales"] = df["Sales"].shift(2)

# 3. Remove rows with missing features
df = df.dropna().reset_index(drop=True)

# 4. Define inputs and output
X = df[["Previous_Sales", "Previous_2_Sales"]]
y = df["Sales"]

# 5. Reserve the last two months for testing
X_train = X.iloc[:-2]
y_train = y.iloc[:-2]

if len(X_train) < 2:
    raise ValueError("Please provide at least 6 monthly sales rows.")

# 6. Define models
linear_model = LinearRegression()

forest_model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

# 7. Train models
linear_model.fit(X_train, y_train)
forest_model.fit(X_train, y_train)

# 8. Forecast the last two months recursively
def forecast_two_months(model, history):
    history = list(history)
    predictions = []

    for _ in range(2):
        inputs = pd.DataFrame({
            "Previous_Sales": [history[-1]],
            "Previous_2_Sales": [history[-2]]
        })

        prediction = max(0, float(model.predict(inputs)[0]))
        predictions.append(prediction)
        history.append(prediction)

    return predictions

training_sales = df["Sales"].iloc[:-2].tolist()
actual_sales = df["Sales"].iloc[-2:]

linear_predictions = forecast_two_months(
    linear_model, training_sales
)

forest_predictions = forecast_two_months(
    forest_model, training_sales
)

# 9. Calculate errors
linear_mae = mean_absolute_error(
    actual_sales, linear_predictions
)

forest_mae = mean_absolute_error(
    actual_sales, forest_predictions
)

# 10. Compare results
print("Actual sales:", actual_sales.tolist())
print("Linear predictions:", linear_predictions)
print("Forest predictions:", forest_predictions)

print(f"Linear Regression MAE: {linear_mae:.2f}")
print(f"Random Forest MAE: {forest_mae:.2f}")