from pathlib import Path

import pandas as pd

raw = Path("data/raw")
output = Path("data/processed")
output.mkdir(parents=True, exist_ok=True)

# Read the calendar
calendar = pd.read_csv(raw / "calendar.csv")
calendar["date"] = pd.to_datetime(calendar["date"])

sales_file = raw / "sales_train_evaluation.csv.zip"

# Identify daily sales columns
columns = pd.read_csv(sales_file, nrows=0).columns
days = [col for col in columns if col.startswith("d_")]

# Process the large file in smaller chunks
daily_sales = pd.Series(0.0, index=days)
matched_rows = 0

for chunk in pd.read_csv(
    sales_file,
    usecols=["store_id"] + days,
    chunksize=100
):
    store = chunk[chunk["store_id"] == "CA_1"]
    matched_rows += len(store)
    daily_sales += store[days].sum()

if matched_rows == 0:
    raise ValueError("Store CA_1 was not found.")

# Connect day codes to calendar dates
daily = pd.DataFrame({
    "d": days,
    "Sales": daily_sales.reindex(days).to_numpy()
})

daily = daily.merge(
    calendar[["d", "date"]],
    on="d",
    how="left",
    validate="one_to_one"
)

if daily["date"].isna().any():
    raise ValueError("Some sales days have no calendar date.")

# Add daily units into monthly totals
monthly = (
    daily.set_index("date")["Sales"]
    .sort_index()
    .resample("MS")
    .agg(["sum", "count"])
)

# Keep complete months only
monthly = monthly[
    monthly["count"] == monthly.index.days_in_month
]

monthly = (
    monthly[["sum"]]
    .rename(columns={"sum": "Sales"})
    .reset_index()
    .rename(columns={"date": "Date"})
)

monthly.to_csv(
    output / "m5_ca1_monthly.csv",
    index=False
)

print(monthly.head())
print("Monthly rows:", len(monthly))
print("Saved to data/processed/m5_ca1_monthly.csv")