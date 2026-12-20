import os
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")


# =====================================================
# 1. CONFIGURATION
# =====================================================

DATA_FILE = "data/processed/weekly_hospital_demand.csv"

OUTPUT_DIR = "data/forecasts"

os.makedirs(OUTPUT_DIR, exist_ok=True)

TARGETS = [
    "opd_visits",
    "admissions",
    "lab_tests",
    "total_billing"
]

HORIZON = 13
SEASONAL_PERIOD = 52
FOURIER_ORDER = 3

INITIAL_TRAIN_SIZE = 104
STEP_SIZE = 13


# =====================================================
# 2. LOAD DATA
# =====================================================

def load_data():

    print("\nLOADING WEEKLY DATA")

    if not os.path.exists(DATA_FILE):
        raise FileNotFoundError(
            f"Dataset not found: {DATA_FILE}"
        )

    df = pd.read_csv(DATA_FILE)

    df["week_start"] = pd.to_datetime(
        df["week_start"]
    )

    df = df.sort_values(
        ["hospital_id", "week_start"]
    ).reset_index(drop=True)

    print("Total Records:", len(df))
    print("Hospitals:", df["hospital_id"].nunique())

    return df


# =====================================================
# 3. METRICS
# =====================================================

def calculate_metrics(actual, predicted):

    actual = np.asarray(actual, dtype=float)

    predicted = np.asarray(predicted, dtype=float)

    errors = actual - predicted

    mae = np.mean(np.abs(errors))

    rmse = np.sqrt(np.mean(errors ** 2))

    non_zero = actual != 0

    if np.any(non_zero):

        mape = np.mean(
            np.abs(
                errors[non_zero] / actual[non_zero]
            )
        ) * 100

    else:
        mape = np.nan

    bias = np.mean(predicted - actual)

    return mae, rmse, mape, bias


# =====================================================
# 4. SEASONAL NAIVE MODEL
# =====================================================

def seasonal_naive_forecast(history, horizon):

    history = np.asarray(
        history, dtype=float
    )

    if len(history) < SEASONAL_PERIOD:

        return None

    forecast = history[
        -SEASONAL_PERIOD:
        -SEASONAL_PERIOD + horizon
    ]

    return forecast


# =====================================================
# 5. FOURIER FEATURES
# =====================================================

def create_fourier_features(time_index):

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


# =====================================================
# 6. FOURIER REGRESSION
# =====================================================

def fourier_forecast(history, horizon):

    history = np.asarray(
        history, dtype=float
    )

    valid = np.isfinite(history)

    history = history[valid]

    if len(history) < SEASONAL_PERIOD:

        return None

    time_index = np.arange(len(history))

    X_train = create_fourier_features(
        time_index
    )

    penalty = np.eye(
        X_train.shape[1]
    ) * 1.0

    penalty[0, 0] = 0

    penalty[1, 1] = 0

    coefficients = np.linalg.solve(
        X_train.T @ X_train + penalty,
        X_train.T @ history
    )

    future_index = np.arange(
        len(history),
        len(history) + horizon
    )

    X_future = create_fourier_features(
        future_index
    )

    predictions = X_future @ coefficients

    return np.maximum(predictions, 0)


# =====================================================
# 7. CUSTOM HOLT-WINTERS ETS
# =====================================================

def holt_winters_forecast(history, horizon):

    y = np.asarray(
        history, dtype=float
    )

    y = y[np.isfinite(y)]

    period = SEASONAL_PERIOD

    # Minimum 104 observations required

    if len(y) < 2 * period:

        return None

    alpha = 0.3

    beta = 0.1

    gamma = 0.2

    level = np.mean(y[:period])

    trend = (
        np.mean(y[period:2 * period])
        - np.mean(y[:period])
    ) / period

    seasonal = (
        y[:period] - np.mean(y[:period])
    )

    for t in range(len(y)):

        season_index = t % period

        previous_level = level

        level = (
            alpha * (
                y[t] - seasonal[season_index]
            )
            + (1 - alpha) * (
                level + trend
            )
        )

        trend = (
            beta * (
                level - previous_level
            )
            + (1 - beta) * trend
        )

        seasonal[season_index] = (
            gamma * (
                y[t] - level
            )
            + (1 - gamma) * seasonal[season_index]
        )

    predictions = []

    for step in range(horizon):

        season_index = (
            len(y) + step
        ) % period

        prediction = (
            level
            + (step + 1) * trend
            + seasonal[season_index]
        )

        predictions.append(
            max(prediction, 0)
        )

    return np.asarray(predictions)


# =====================================================
# 8. ROLLING ORIGIN BACKTESTING
# =====================================================

def run_backtesting(df):

    results = []

    hospitals = sorted(
        df["hospital_id"].unique()
    )

    print("\nROLLING-ORIGIN BACKTEST STARTED")

    for hospital in hospitals:

        hospital_df = (
            df[df["hospital_id"] == hospital]
            .sort_values("week_start")
            .reset_index(drop=True)
        )

        print("\nHospital:", hospital)

        for target in TARGETS:

            values = pd.to_numeric(
                hospital_df[target],
                errors="coerce"
            ).to_numpy(dtype=float)

            if not np.isfinite(values).all():

                raise ValueError(
                    f"Missing or invalid values: "
                    f"{hospital} | {target}"
                )

            print(
                "\nBacktesting:",
                hospital,
                "|",
                target
            )

            origins = range(
                INITIAL_TRAIN_SIZE,
                len(values) - HORIZON + 1,
                STEP_SIZE
            )

            fold_count = 0

            for origin in origins:

                fold_count += 1

                history = values[:origin]

                actual = values[
                    origin:origin + HORIZON
                ]

                # All models evaluated on same fold

                forecasts = {}

                # Seasonal Naive

                forecasts["Seasonal Naive"] = (
                    seasonal_naive_forecast(
                        history,
                        HORIZON
                    )
                )

                # Fourier Regression

                forecasts["Fourier Regression"] = (
                    fourier_forecast(
                        history,
                        HORIZON
                    )
                )

                # ETS

                forecasts["ETS"] = (
                    holt_winters_forecast(
                        history,
                        HORIZON
                    )
                )

                for model_name, predicted in forecasts.items():

                    if predicted is None:
                        continue

                    mae, rmse, mape, bias = (
                        calculate_metrics(
                            actual,
                            predicted
                        )
                    )

                    results.append({

                        "hospital_id": hospital,

                        "target": target,

                        "model": model_name,

                        "fold": fold_count,

                        "origin_week": hospital_df.iloc[
                            origin
                        ]["week_start"],

                        "train_size": len(history),

                        "horizon": HORIZON,

                        "MAE": mae,

                        "RMSE": rmse,

                        "MAPE": mape,

                        "Bias": bias

                    })

            print(
                "Validation folds:",
                fold_count
            )

    return pd.DataFrame(results)


# =====================================================
# 9. MODEL PERFORMANCE SUMMARY
# =====================================================

def summarize_results(results):

    if results.empty:

        raise ValueError(
            "No backtesting results generated."
        )

    summary = (
        results.groupby(
            ["hospital_id", "target", "model"]
        )[
            ["MAE", "RMSE", "MAPE", "Bias"]
        ]
        .mean()
        .reset_index()
    )

    overall = (
        results.groupby("model")[
            ["MAE", "RMSE", "MAPE", "Bias"]
        ]
        .mean()
        .reset_index()
        .sort_values("MAPE")
    )

    best_models = (
        summary.sort_values(
            [
                "hospital_id",
                "target",
                "MAPE"
            ]
        )
        .groupby(
            ["hospital_id", "target"],
            as_index=False
        )
        .first()
    )

    return summary, overall, best_models


# =====================================================
# 10. SAVE OUTPUT FILES
# =====================================================

def save_results(
    results,
    summary,
    overall,
    best_models
):

    output_files = {

        "rolling_backtest_results.csv": results,

        "rolling_backtest_summary.csv": summary,

        "rolling_backtest_overall.csv": overall,

        "rolling_backtest_best_models.csv": best_models

    }

    for filename, dataframe in output_files.items():

        path = os.path.join(
            OUTPUT_DIR,
            filename
        )

        dataframe.to_csv(
            path,
            index=False
        )

        print("\nSaved:", path)


# =====================================================
# 11. MAIN FUNCTION
# =====================================================

def main():

    print("\n========================================")

    print("HEALTHCARE DEMAND FORECASTING")

    print("ROLLING-ORIGIN BACKTESTING")

    print("========================================")

    df = load_data()

    results = run_backtesting(df)

    summary, overall, best_models = (
        summarize_results(results)
    )

    save_results(
        results,
        summary,
        overall,
        best_models
    )

    print("\n========================================")

    print("OVERALL MODEL PERFORMANCE")

    print("========================================")

    print(
        overall.round(2).to_string(index=False)
    )

    print("\n========================================")

    print("BEST MODELS BY HOSPITAL")

    print("========================================")

    print(
        best_models.round(2).to_string(index=False)
    )

    print("\nTotal Evaluation Records:", len(results))

    print("\nROLLING BACKTEST COMPLETED SUCCESSFULLY")


if __name__ == "__main__":

    main()