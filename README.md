# 📈 Sales Forecasting Dashboard

[![Python Tests](https://github.com/akshaychaturvedi01/sales-forecasting-dashboard/actions/workflows/tests.yml/badge.svg)](https://github.com/akshaychaturvedi01/sales-forecasting-dashboard/actions/workflows/tests.yml)

An interactive machine learning dashboard for forecasting monthly sales using Python, Streamlit, and Scikit-learn.

## 🚀 Live Demo

[Launch Sales Forecasting Dashboard](https://sales-forecasting-dashboard-a.streamlit.app/)

## 📸 Dashboard Preview

### Main Dashboard
![Dashboard](images/dashboard.png)

### Sales Forecast
![Forecast](images/forecast.png)

### Model Comparison
![Model Comparison](images/model-comparison.png)

## 🎯 Problem Statement

Businesses need to estimate future sales for inventory planning, budgeting, and resource allocation.

This project explores how historical monthly sales can be used to generate forecasts and compare machine learning models.

## ✨ Features

- Upload monthly sales CSV files
- Choose Linear Regression or Random Forest
- Compare models using Mean Absolute Error (MAE)
- Forecast up to 12 months
- Visualize historical and predicted sales
- Download forecast results as CSV
- Run automated tests with Pytest and GitHub Actions

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Application logic |
| Pandas | Data processing |
| NumPy | Numerical operations |
| Scikit-learn | Machine learning |
| Streamlit | Interactive dashboard |
| Pytest | Automated testing |
| GitHub Actions | Continuous integration |

## 🧠 Machine Learning Approach

### Linear Regression
Estimates sales from previous sales values using a linear relationship.

### Random Forest
Combines predictions from multiple decision trees to model more complex relationships.

### Feature Engineering
The models use sales from the previous one and two months as inputs.

### Model Evaluation
The dashboard reserves the last two months for testing and reports MAE. Multi-month forecasts use earlier predictions as inputs when actual future sales are unavailable.

### Further Experiments
The project includes scripts for time-series cross-validation and Random Forest hyperparameter tuning.

## 📂 Project Structure

```text
sales-forecasting-dashboard/
├── app.py
├── src/
│   ├── __init__.py
│   └── forecasting.py
├── tests/
│   └── test_forecasting.py
├── images/
├── .github/
│   └── workflows/
│       └── tests.yml
├── cross_validation.py
├── tune_model.py
├── sales.csv
├── requirements.txt
└── README.md
```

## ⚙️ Installation

Clone the repository.

```bash
git clone https://github.com/akshaychaturvedi01/sales-forecasting-dashboard.git
cd sales-forecasting-dashboard
```

Create a virtual environment.

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies.

```bash
python -m pip install -r requirements.txt
```

## ▶️ Run the Dashboard

```bash
python -m streamlit run app.py
```

## 📊 CSV Format

Upload one row per consecutive month with `Date` and `Sales` columns.

```csv
Date,Sales
2026-01-01,100
2026-02-01,130
2026-03-01,115
2026-04-01,160
2026-05-01,145
2026-06-01,190
2026-07-01,175
2026-08-01,210
```

## 🧪 Run Tests

```bash
python -m pip install pytest
python -m pytest
```

GitHub Actions also runs the tests on pushes to main and pull requests targeting main.

## ⚠️ Limitations

- The included sample data is for demonstration.
- Short histories provide limited evidence of model reliability.
- The current features do not explicitly model holidays or annual seasonality.
- Forecasts are estimates and should be validated with real sales data.

## 🔮 Future Improvements

- Add seasonal features
- Compare against a naïve forecasting baseline
- Evaluate with longer historical datasets
- Add forecast uncertainty estimates