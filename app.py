import streamlit as st
import pandas as pd
import numpy as np

from src.seasonal import (
    seasonal_forecast,
    explain_seasonal_model )
from sklearn.metrics import mean_absolute_error
from src.validation import rolling_validation
from src.intervals import forecast_intervals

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
    [
        "Linear Regression",
        "Random Forest",
        "Seasonal Linear Regression"
    ]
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

    if model_choice == "Seasonal Linear Regression" and len(df) < 26:
        st.warning("Upload at least 26 months for seasonal forecasting.")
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
        if len(df) >= 26:
            seasonal_test = seasonal_forecast(df.iloc[:-2], 2)

            seasonal_mae = mean_absolute_error(
                df["Sales"].iloc[-2:],
                seasonal_test["Forecast"]
        )

            scores = pd.concat([
                scores,
                pd.DataFrame([{
                    "Model": "Seasonal Linear Regression",
                    "MAE": seasonal_mae
        }])
    ], ignore_index=True)

               # Seasonal baseline evaluation
        if len(df) >= 14:
            baseline_predictions = df["Sales"].iloc[-14:-12].to_numpy()

            baseline_mae = mean_absolute_error(
                df["Sales"].iloc[-2:],
                baseline_predictions
            )

            scores = pd.concat([
                scores,
                pd.DataFrame([{
                    "Model": "Seasonal Baseline",
                    "MAE": baseline_mae
                }])
            ], ignore_index=True)

        st.subheader("Model Comparison")
        st.dataframe(scores.sort_values("MAE"))
                
        if len(df) >= 36:
            with st.expander("Rolling Validation Results"):
                rolling_scores = rolling_validation(df)

                st.dataframe(rolling_scores)

                average_scores = (
                    rolling_scores.groupby("Model")["MAE"]
                    .mean()
                    .sort_values()
                )

                st.subheader("Average Validation MAE")

                st.bar_chart(average_scores)

                st.metric(
                    "Lowest Average MAE",
                    f"{average_scores.iloc[0]:,.2f}"
                )

                st.write("Best model", average_scores.index[0])

        if len(df) >= 26:
                st.subheader("Seasonal Model Accuracy")

                test_data = df.iloc[-2:].copy()

                test_forecast = seasonal_forecast(
                    df.iloc[:-2], 2
            )

        comparison = pd.DataFrame({
                "Date": test_data["Date"].to_numpy(),
                "Actual Sales": test_data["Sales"].to_numpy(),
                "Predicted Sales":
                test_forecast["Forecast"].to_numpy()
            })

        comparison["Absolute Error"] = (
                comparison["Actual Sales"]
                - comparison["Predicted Sales"]
            ).abs()

        st.line_chart(
                comparison,
                x="Date",
                y=["Actual Sales", "Predicted Sales"]
            )

        st.dataframe(comparison)

        st.metric(
                "Seasonal Model MAE",
                f"{comparison['Absolute Error'].mean():,.2f}"
            )

        if model_choice == "Seasonal Linear Regression":
            forecast = seasonal_forecast(df, months)
        else:
            forecast = generate_forecast(df, model_choice, months)

        if model_choice == "Seasonal Linear Regression":
            if len(df) >= 24 + 3 * months:
                intervals = forecast_intervals(
                    df, forecast, months
                )

                st.subheader("Forecast Uncertainty")

                st.line_chart(
                    intervals,
                    x="Date",
                    y=["Lower", "Forecast", "Upper"]
                )

                st.dataframe(intervals)

                st.caption(
                    "Approximate ranges based on historical "
                    "forecast errors."
                )
            else:
                st.info(
                    "Upload more monthly history to estimate "
                    "uncertainty ranges."
                )
                if model_choice == "Seasonal Linear Regression":
                    with st.expander("Model Explainability"):
                        coefficients = explain_seasonal_model(df)

                st.dataframe(coefficients)

                st.bar_chart(
                    coefficients.set_index("Feature")
                )

                st.caption(
                    "Coefficients describe how the fitted "
                    "model uses each feature."
                )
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