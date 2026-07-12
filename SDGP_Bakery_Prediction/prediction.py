import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

# ==============================================
# Create folders

os.makedirs("predictions", exist_ok=True)
os.makedirs("evaluation", exist_ok=True)

# ==================================
# Load data

coffee = pd.read_csv("cleaned_data/Cleaned_Coffee.csv")
croissant = pd.read_csv("cleaned_data/Cleaned_Croissant.csv")

coffee["Date"] = pd.to_datetime(
    coffee["Date"],
    format="mixed",
    dayfirst=True
)

croissant["Date"] = pd.to_datetime(
    croissant["Date"],
    format="mixed",
    dayfirst=True
)

# ================================================
# Function to create lag features

def create_lag_dataset(series, lag=7):

    df = pd.DataFrame()

    for i in range(1, lag + 1):
        df[f"Lag_{i}"] = series.shift(i)

    df["Target"] = series

    df = df.dropna()

    return df

# ====================================
# Forecast Function

def forecast_product(series, name, weeks):

    lag = 7

    days = weeks * 7
    series = series.tail(days).reset_index(drop=True)
    print(f"{name}: Using {len(series)} training days")

    df = create_lag_dataset(series, lag)

    X = df.drop("Target", axis=1)

    y = df["Target"]

    # Models
    lr = LinearRegression()

    rf = RandomForestRegressor(
        n_estimators=200,
        random_state=42
    )

    lr.fit(X, y)
    rf.fit(X, y)

    # Accuracy

    lr_train = lr.predict(X)
    rf_train = rf.predict(X)

    metrics = {

        "Product": name,

        "LR_MAE":
        mean_absolute_error(y, lr_train),

        "LR_RMSE":
        np.sqrt(mean_squared_error(y, lr_train)),

        "LR_R2":
        r2_score(y, lr_train),

        "RF_MAE":
        mean_absolute_error(y, rf_train),

        "RF_RMSE":
        np.sqrt(mean_squared_error(y, rf_train)),

        "RF_R2":
        r2_score(y, rf_train),
    }

    # Recursive Forecast

    history = list(series.values)

    future = []

    for i in range(28):

        x = pd.DataFrame(
            [history[-lag:]],
            columns=[f"Lag_{j}" for j in range(1, lag + 1)]
        )

        pred = rf.predict(x)[0]

        future.append(pred)

        history.append(pred)

    return future, metrics


def predict_sales(coffee, croissant, weeks=6):

    # ===============================================
    # Convert Date Columns

    coffee = coffee.copy()
    croissant = croissant.copy()

    coffee["Date"] = pd.to_datetime(
        coffee["Date"],
        errors="coerce",
        dayfirst=True
    )

    croissant["Date"] = pd.to_datetime(
        croissant["Date"],
        errors="coerce",
        dayfirst=True
    )

    coffee = coffee.dropna(subset=["Date"])
    croissant = croissant.dropna(subset=["Date"])

    coffee = coffee.sort_values("Date").reset_index(drop=True)
    croissant = croissant.sort_values("Date").reset_index(drop=True)

    # ======================================
    # Create Future Dates
   
    future_dates = pd.date_range(
        start=coffee["Date"].iloc[-1] + pd.Timedelta(days=1),
        periods=28,
        freq="D"
    )

    prediction = pd.DataFrame()
    prediction["Date"] = future_dates

    evaluation = []

    print(f"Training Weeks: {weeks}")

    # ===================================
    # Coffee Products

    coffee_products = [
        c for c in coffee.columns
        if c != "Date"
    ]

    for product in coffee_products:

        pred, metric = forecast_product(
            coffee[product],
            product,
            weeks
        )

        prediction[product] = pred
        evaluation.append(metric)

    # ================================
    # Croissant

    pred, metric = forecast_product(
        croissant["Number Sold"],
        "Croissant",
        weeks
    )

    prediction["Croissant"] = pred
    evaluation.append(metric)

    evaluation = pd.DataFrame(evaluation)

    return prediction, evaluation

if __name__ == "__main__":

    prediction, evaluation = predict_sales(
        coffee,
        croissant,
        weeks=6
    )

    prediction.to_csv(
        "predictions/Predicted_Sales.csv",
        index=False
    )

    evaluation.to_csv(
        "evaluation/model_accuracy.csv",
        index=False
    )

    print("Prediction completed successfully!")