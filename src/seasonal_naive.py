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


# ==========================================
# 2. LOAD DATA
# ==========================================

train_df = pd.read_csv(TRAIN_FILE)

test_df = pd.read_csv(TEST_FILE)

train_df["week_start"] = pd.to_datetime(
    train_df["week_start"]
)

test_df["week_start"] = pd.to_datetime(
    test_df["week_start"]
)

print("\nSEASONAL NAIVE FORECASTING")
print("Training Records:", len(train_df))
print("Testing Records:", len(test_df))


# ==========================================
# 3. METRIC FUNCTIONS
# ==========================================

def calculate_metrics(actual, predicted):

    actual = np.array(actual, dtype=float)

    predicted = np.array(predicted, dtype=float)

    mae = np.mean(
        np.abs(actual - predicted)
    )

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
# 4. GENERATE FORECASTS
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

        history = hospital_train[target].values

        actual = hospital_test[target].values

        if len(history) < SEASONAL_PERIOD:
            raise ValueError(
                f"Insufficient history for {hospital}"
            )

        # Previous year's corresponding 13 weeks
        predicted = history[-SEASONAL_PERIOD:][
            :len(hospital_test)
        ]

        for i in range(len(actual)):

            forecast_results.append({
                "hospital_id": hospital,
                "week_start": hospital_test.loc[i, "week_start"],
                "target": target,
                "actual": actual[i],
                "forecast": predicted[i],
                "model": "Seasonal_Naive"
            })

        mae, rmse, mape, bias = calculate_metrics(
            actual,
            predicted
        )

        metric_results.append({
            "hospital_id": hospital,
            "target": target,
            "model": "Seasonal_Naive",
            "MAE": mae,
            "RMSE": rmse,
            "MAPE": mape,
            "Bias": bias
        })


# ==========================================
# 5. SAVE RESULTS
# ==========================================

forecast_df = pd.DataFrame(forecast_results)

metrics_df = pd.DataFrame(metric_results)

forecast_df.to_csv(
    f"{OUTPUT_DIR}/seasonal_naive_forecasts.csv",
    index=False
)

metrics_df.to_csv(
    f"{OUTPUT_DIR}/seasonal_naive_metrics.csv",
    index=False
)


# ==========================================
# 6. DISPLAY RESULTS
# ==========================================

print("\nFORECAST METRICS")

print(
    metrics_df.round(2).to_string(index=False)
)

print("\nOVERALL MODEL PERFORMANCE")

print(
    metrics_df.groupby("target")[
        ["MAE", "RMSE", "MAPE", "Bias"]
    ].mean().round(2)
)

print("\n====================================")
print("SEASONAL NAIVE MODEL COMPLETED")
print("====================================")

print("Forecast File:")
print("data/forecasts/seasonal_naive_forecasts.csv")

print("\nMetrics File:")
print("data/forecasts/seasonal_naive_metrics.csv")