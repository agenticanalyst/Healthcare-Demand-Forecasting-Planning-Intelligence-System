import os
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")


# ==========================================
# 1. CONFIGURATION
# ==========================================

TRAIN_FILE = "data/processed/forecast_train.csv"
TEST_FILE = "data/processed/forecast_test.csv"

OUTPUT_DIR = "data/forecasts"

TARGETS = [
    "opd_visits",
    "admissions",
    "lab_tests",
    "total_billing"
]

HORIZON = 13
SEASONAL_PERIOD = 52
FOURIER_ORDER = 3

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ==========================================
# 2. LOAD DATA
# ==========================================

def load_data():

    print("\nLOADING FORECASTING DATA")

    train = pd.read_csv(TRAIN_FILE)
    test = pd.read_csv(TEST_FILE)

    train["week_start"] = pd.to_datetime(
        train["week_start"]
    )

    test["week_start"] = pd.to_datetime(
        test["week_start"]
    )

    train = train.sort_values(
        ["hospital_id", "week_start"]
    )

    test = test.sort_values(
        ["hospital_id", "week_start"]
    )

    print("Training Records:", len(train))
    print("Testing Records:", len(test))

    return train, test


# ==========================================
# 3. FOURIER FEATURES
# ==========================================

def create_features(time_index):

    time_index = np.asarray(
        time_index, dtype=float
    )

    features = [
        np.ones(len(time_index)),
        time_index
    ]

    for k in range(1, FOURIER_ORDER + 1):

        features.append(
            np.sin(
                2 * np.pi * k * time_index
                / SEASONAL_PERIOD
            )
        )

        features.append(
            np.cos(
                2 * np.pi * k * time_index
                / SEASONAL_PERIOD
            )
        )

    return np.column_stack(features)


# ==========================================
# 4. TRAIN MODEL
# ==========================================

def train_fourier_model(training_data, horizon):

    y = pd.to_numeric(
        training_data["target_value"],
        errors="coerce"
    ).to_numpy(dtype=float)

    y = np.where(
        np.isfinite(y),
        y,
        np.nan
    )

    valid = ~np.isnan(y)

    y = y[valid]

    if len(y) < 52:

        raise ValueError(
            "At least 52 valid observations required."
        )

    # Sequential weekly time index
    time_index = np.arange(len(y))

    X = create_features(time_index)

    # Ridge regularization
    penalty = np.eye(X.shape[1]) * 1.0

    penalty[0, 0] = 0
    penalty[1, 1] = 0

    coefficients = np.linalg.solve(
        X.T @ X + penalty,
        X.T @ y
    )

    fitted = X @ coefficients

    residuals = y - fitted

    degrees_freedom = max(
        len(y) - X.shape[1],
        1
    )

    residual_std = np.sqrt(
        np.sum(residuals ** 2)
        / degrees_freedom
    )

    # Future predictions
    future_index = np.arange(
        len(y),
        len(y) + horizon
    )

    future_X = create_features(
        future_index
    )

    predictions = future_X @ coefficients

    predictions = np.maximum(
        predictions, 0
    )

    # Approximate 80% prediction interval
    margin = 1.2816 * residual_std

    lower = np.maximum(
        predictions - margin, 0
    )

    upper = predictions + margin

    return predictions, lower, upper


# ==========================================
# 5. METRICS
# ==========================================

def calculate_metrics(actual, predicted):

    actual = np.asarray(
        actual, dtype=float
    )

    predicted = np.asarray(
        predicted, dtype=float
    )

    errors = actual - predicted

    mae = np.mean(
        np.abs(errors)
    )

    rmse = np.sqrt(
        np.mean(errors ** 2)
    )

    non_zero = actual != 0

    if np.any(non_zero):

        mape = np.mean(
            np.abs(
                errors[non_zero]
                / actual[non_zero]
            )
        ) * 100

    else:

        mape = np.nan

    bias = np.mean(
        predicted - actual
    )

    return mae, rmse, mape, bias


# ==========================================
# 6. FORECASTING
# ==========================================

def run_forecasting():

    train_df, test_df = load_data()

    forecast_results = []
    metric_results = []

    hospitals = sorted(
        test_df["hospital_id"].unique()
    )

    print("\nFOURIER SEASONAL FORECASTING STARTED")

    for hospital in hospitals:

        hospital_train = train_df[
            train_df["hospital_id"] == hospital
        ].sort_values("week_start")

        hospital_test = test_df[
            test_df["hospital_id"] == hospital
        ].sort_values("week_start")

        for target in TARGETS:

            print(
                f"\nTraining: {hospital} | {target}"
            )

            model_input = hospital_train[
                ["week_start", target]
            ].copy()

            model_input = model_input.rename(
                columns={
                    target: "target_value"
                }
            )

            actual = pd.to_numeric(
                hospital_test[target],
                errors="coerce"
            ).to_numpy(dtype=float)

            if not np.isfinite(actual).all():

                raise ValueError(
                    f"Invalid test values: {hospital} | {target}"
                )

            predictions, lower, upper = train_fourier_model(
                model_input,
                len(hospital_test)
            )

            mae, rmse, mape, bias = calculate_metrics(
                actual,
                predictions
            )

            metric_results.append({

                "hospital_id": hospital,
                "target": target,
                "model": "Fourier Regression",
                "MAE": mae,
                "RMSE": rmse,
                "MAPE": mape,
                "Bias": bias

            })

            for i in range(len(actual)):

                forecast_results.append({

                    "hospital_id": hospital,

                    "week_start": hospital_test.iloc[i][
                        "week_start"
                    ],

                    "target": target,

                    "actual": actual[i],

                    "forecast": predictions[i],

                    "lower_80": lower[i],

                    "upper_80": upper[i],

                    "model": "Fourier Regression"

                })

            print(
                f"SUCCESS | MAPE: {mape:.2f}%"
            )

    # ======================================
    # 7. SAVE RESULTS
    # ======================================

    forecast_df = pd.DataFrame(
        forecast_results
    )

    metrics_df = pd.DataFrame(
        metric_results
    )

    forecast_path = os.path.join(
        OUTPUT_DIR,
        "fourier_forecasts.csv"
    )

    metrics_path = os.path.join(
        OUTPUT_DIR,
        "fourier_metrics.csv"
    )

    forecast_df.to_csv(
        forecast_path,
        index=False
    )

    metrics_df.to_csv(
        metrics_path,
        index=False
    )

    # ======================================
    # 8. DISPLAY RESULTS
    # ======================================

    print("\n====================================")
    print("FOURIER MODEL PERFORMANCE")
    print("====================================")

    print(
        metrics_df.round(2).to_string(index=False)
    )

    print("\nOVERALL PERFORMANCE")

    print(
        metrics_df.groupby("target")[
            ["MAE", "RMSE", "MAPE", "Bias"]
        ].mean().round(2)
    )

    print("\n====================================")
    print("FORECASTING COMPLETED")
    print("====================================")

    print("Total Forecasts:", len(forecast_df))

    print("Forecasts:", forecast_path)

    print("Metrics:", metrics_path)


# ==========================================
# 9. MAIN
# ==========================================

if __name__ == "__main__":

    run_forecasting()