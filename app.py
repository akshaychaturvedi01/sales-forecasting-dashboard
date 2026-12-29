import streamlit as st
import pandas as pd
import numpy as np

from src.forecasting import (
    create_features,
    evaluate_models,
    generate_forecast
)

st.set_page_config(
    page_title="Sales Forecasting Dashboard",
    page_icon="📈",
    layout="wide"
)

st.title("📈 Sales Forecasting Dashboard")

st.sidebar.header("Forecast Settings")

model_choice = st.sidebar.selectbox(
    "Choose a model",
    ["Linear Regression", "Random Forest"]
)

months = st.sidebar.slider("Forecast months", 1, 12, 3)

uploaded_file = st.file_uploader(
    "Upload monthly sales CSV",
    type=["csv"]
)

if uploaded_file is None:
    st.info("Upload a CSV to begin.")
    st.stop()

try:
    df = pd.read_csv(uploaded_file)

    if not {"Date", "Sales"}.issubset(df.columns):
        st.error("CSV must contain Date and Sales columns.")
        st.stop()

    df["Date"] = pd.to_datetime(df["Date"], errors="raise")
    df["Sales"] = pd.to_numeric(df["Sales"], errors="raise")
    df = df.sort_values("Date").reset_index(drop=True)

    if (
        df[["Date", "Sales"]].isna().any().any()
        or not np.isfinite(df["Sales"]).all()
        or (df["Sales"] < 0).any()
    ):
        st.error("Enter valid dates and non-negative sales.")
        st.stop()

    if len(df) < 8:
        st.error("Provide at least 8 months of sales.")
        st.stop()

    monthly = df["Date"].dt.to_period("M")

    if not np.all(np.diff(monthly.astype("int64")) == 1):
        st.error("Provide one row per month without gaps.")
        st.stop()

    st.subheader("Historical Sales")
    st.dataframe(df[["Date", "Sales"]])

    col1, col2 = st.columns(2)
    col1.metric("Total Sales", f"{df['Sales'].sum():,.1f}")
    col2.metric("Average Sales", f"{df['Sales'].mean():,.1f}")

    with st.expander("View Features"):
        st.dataframe(create_features(df))

    if st.button("Generate Forecast", type="primary"):
        scores = evaluate_models(df)

        st.subheader("Model Comparison")
        st.dataframe(scores)

        forecast = generate_forecast(df, model_choice, months)

        st.subheader("Forecast Results")
        st.metric(
            "Forecast Units",
            f"{forecast['Forecast'].sum():,.1f}"
        )

        history = df[["Date", "Sales"]].copy()
        history["Date"] = history["Date"].dt.to_period("M").dt.to_timestamp()

        chart = pd.concat([
            history.rename(columns={"Sales": "Historical"}),
            forecast.rename(columns={"Forecast": "Predicted"})
        ], ignore_index=True)

        st.line_chart(chart, x="Date")
        st.dataframe(forecast)

        st.download_button(
            "Download Forecast CSV",
            data=forecast.to_csv(index=False).encode("utf-8"),
            file_name="sales_forecast.csv",
            mime="text/csv"
        )

except (ValueError, KeyError, OverflowError) as error:
    st.error(f"Unable to process CSV: {error}")