import os
import pandas as pd
import numpy as np

# ==========================================
# 1. CONFIGURATION
# ==========================================

TRAIN_FILE = "data/processed/forecast_train.csv"
TEST_FILE = "data/processed/forecast_test.csv"

OUTPUT_DIR = "data/forecasts"

os.makedirs(OUTPUT_DIR, exist_ok=True)

TARGETS = [
    "opd_visits",
    "admissions",
    "lab_tests",
    "total_billing"
]

SEASONAL_PERIOD = 52
HORIZON = 13

ALPHA = 0.3
BETA = 0.1
GAMMA = 0.2


# ==========================================
# 2. LOAD DATA
# ==========================================

train_df = pd.read_csv(TRAIN_FILE)
test_df = pd.read_csv(TEST_FILE)

train_df["week_start"] = pd.to_datetime(train_df["week_start"])
test_df["week_start"] = pd.to_datetime(test_df["week_start"])

print("\nCUSTOM HOLT-WINTERS FORECASTING")


# ==========================================
# 3. METRICS
# ==========================================

def calculate_metrics(actual, predicted):

    actual = np.array(actual, dtype=float)
    predicted = np.array(predicted, dtype=float)

    mae = np.mean(np.abs(actual - predicted))

    rmse = np.sqrt(
        np.mean((actual - predicted) ** 2)
    )

    non_zero = actual != 0

    mape = (
        np.mean(
            np.abs(
                (actual[non_zero] - predicted[non_zero])
                / actual[non_zero]
            )
        ) * 100
    )

    bias = np.mean(predicted - actual)

    return mae, rmse, mape, bias


# ==========================================
# 4. CUSTOM ADDITIVE HOLT-WINTERS
# ==========================================

def holt_winters_forecast(
    values,
    horizon,
    period=52,
    alpha=0.3,
    beta=0.1,
    gamma=0.2
):

    y = np.asarray(values, dtype=float)

    if len(y) < 2 * period:
        raise ValueError(
            "At least two complete seasonal cycles required."
        )

    # Initial level and trend
    level = np.mean(y[:period])

    trend = np.mean(
        (y[period:2 * period] - y[:period]) / period
    )

    # Initial seasonal components
    seasonal = y[:period] - level

    # Update components using training observations
    for t in range(len(y)):

        season_index = t % period

        previous_level = level

        level = (
            alpha * (y[t] - seasonal[season_index])
            + (1 - alpha) * (level + trend)
        )

        trend = (
            beta * (level - previous_level)
            + (1 - beta) * trend
        )

        seasonal[season_index] = (
            gamma * (y[t] - level)
            + (1 - gamma) * seasonal[season_index]
        )

    # Generate future forecasts
    forecasts = []

    for h in range(1, horizon + 1):

        season_index = (
            len(y) + h - 1
        ) % period

        forecast = (
            level
            + h * trend
            + seasonal[season_index]
        )

        forecasts.append(max(0, forecast))

    return np.array(forecasts)


# ==========================================
# 5. TRAIN AND FORECAST
# ==========================================

forecast_results = []
metric_results = []

for hospital in test_df["hospital_id"].unique():

    hospital_train = (
        train_df[
            train_df["hospital_id"] == hospital
        ]
        .sort_values("week_start")
        .reset_index(drop=True)
    )

    hospital_test = (
        test_df[
            test_df["hospital_id"] == hospital
        ]
        .sort_values("week_start")
        .reset_index(drop=True)
    )

    for target in TARGETS:

        print(f"Processing: {hospital} | {target}")

        history = hospital_train[target].values
        actual = hospital_test[target].values

        predicted = holt_winters_forecast(
            history,
            horizon=len(actual),
            period=SEASONAL_PERIOD,
            alpha=ALPHA,
            beta=BETA,
            gamma=GAMMA
        )

        mae, rmse, mape, bias = calculate_metrics(
            actual,
            predicted
        )

        metric_results.append({
            "hospital_id": hospital,
            "target": target,
            "model": "Custom_Holt_Winters",
            "MAE": mae,
            "RMSE": rmse,
            "MAPE": mape,
            "Bias": bias
        })

        for i in range(len(actual)):

            forecast_results.append({
                "hospital_id": hospital,
                "week_start": hospital_test.loc[i, "week_start"],
                "target": target,
                "actual": actual[i],
                "forecast": predicted[i],
                "model": "Custom_Holt_Winters"
            })


# ==========================================
# 6. SAVE RESULTS
# ==========================================

forecast_df = pd.DataFrame(forecast_results)
metrics_df = pd.DataFrame(metric_results)

forecast_df.to_csv(
    f"{OUTPUT_DIR}/ets_forecasts.csv",
    index=False
)

metrics_df.to_csv(
    f"{OUTPUT_DIR}/ets_metrics.csv",
    index=False
)


# ==========================================
# 7. DISPLAY RESULTS
# ==========================================

print("\nETS MODEL PERFORMANCE")

print(
    metrics_df.round(2).to_string(index=False)
)

print("\nOVERALL PERFORMANCE")

print(
    metrics_df.groupby("target")[
        ["MAE", "RMSE", "MAPE", "Bias"]
    ].mean().round(2)
)

print("\nCUSTOM HOLT-WINTERS COMPLETED")
print("Forecasts:", "data/forecasts/ets_forecasts.csv")
print("Metrics:", "data/forecasts/ets_metrics.csv")