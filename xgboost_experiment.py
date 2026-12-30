import pandas as pd
import numpy as np

from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error


# 1. Load Walmart monthly sales
df = pd.read_csv("data/processed/m5_ca1_monthly.csv")

df["Date"] = pd.to_datetime(df["Date"])
df = df.sort_values("Date").reset_index(drop=True)

# 2. Create seasonal features
df["Lag_1"] = df["Sales"].shift(1)
df["Lag_2"] = df["Sales"].shift(2)
df["Lag_12"] = df["Sales"].shift(12)

df["Average_3"] = df["Sales"].shift(1).rolling(3).mean()

month = df["Date"].dt.month

df["Month_sin"] = np.sin(2 * np.pi * month / 12)
df["Month_cos"] = np.cos(2 * np.pi * month / 12)

columns = [
    "Lag_1", "Lag_2", "Lag_12",
    "Average_3", "Month_sin", "Month_cos"
]

features = df.dropna(subset=columns + ["Sales"])

# 3. Reserve the final two months
train = features.iloc[:-2]
test = df.iloc[-2:]

X_train = train[columns]
y_train = train["Sales"]

# 4. Create and train the model
model = XGBRegressor(
    objective="reg:squarederror",
    n_estimators=200,
    max_depth=3,
    learning_rate=0.05,
    random_state=42,
    n_jobs=2
)

model.fit(X_train, y_train)

# 5. Forecast recursively
history = df["Sales"].iloc[:-2].tolist()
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

# 6. Calculate error
mae = mean_absolute_error(test["Sales"], predictions)

print("Actual sales:", test["Sales"].tolist())
print("Predicted sales:", predictions)
print(f"XGBoost MAE: {mae:.2f}")