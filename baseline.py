import pandas as pd
from sklearn.metrics import mean_absolute_error

df = pd.read_csv("data/processed/m5_ca1_monthly.csv")
df = df.sort_values("Date")

train = df.iloc[:-2]
test = df.iloc[-2:]

last_sales = train["Sales"].iloc[-1]

predictions = [last_sales] * len(test)

mae = mean_absolute_error(test["Sales"], predictions)

print("Actual sales:", test["Sales"].tolist())
print("Predictions:", predictions)
print(f"Baseline MAE: {mae:.2f}")