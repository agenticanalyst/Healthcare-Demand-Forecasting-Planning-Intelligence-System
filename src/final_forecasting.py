import os
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")


# =====================================================
# 1. CONFIGURATION
# =====================================================

DATA_FILE = "data/processed/weekly_hospital_demand.csv"

BACKTEST_FILE = (
    "data/forecasts/rolling_backtest_summary.csv"
)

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


# =====================================================
# 2. LOAD DATA
# =====================================================

def load_data():

    print("\nLOADING HISTORICAL DATA")

    df = pd.read_csv(DATA_FILE)

    df["week_start"] = pd.to_datetime(
        df["week_start"]
    )

    df = df.sort_values(
        ["hospital_id", "week_start"]
    ).reset_index(drop=True)

    print("Records:", len(df))
    print("Hospitals:", df["hospital_id"].nunique())

    return df


# =====================================================
# 3. LOAD BEST MODELS
# =====================================================

def load_best_models():

    print("\nLOADING BACKTEST RESULTS")

    if not os.path.exists(BACKTEST_FILE):

        raise FileNotFoundError(BACKTEST_FILE)

    results = pd.read_csv(BACKTEST_FILE)

    best_models = (
        results.sort_values(
            ["hospital_id", "target", "MAPE"]
        )
        .groupby(
            ["hospital_id", "target"],
            as_index=False
        )
        .first()
    )

    return best_models


# =====================================================
# 4. FOURIER FEATURES
# =====================================================

def create_fourier_features(time_index):

    time_index = np.asarray(
        time_index,
        dtype=float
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
# 5. SEASONAL NAIVE
# =====================================================

def seasonal_naive_forecast(history, horizon):

    history = np.asarray(
        history,
        dtype=float
    )

    if len(history) < SEASONAL_PERIOD:

        raise ValueError(
            "Seasonal Naive requires 52 weeks."
        )

    return history[-52:][:horizon]


# =====================================================
# 6. FOURIER REGRESSION
# =====================================================

def fourier_forecast(history, horizon):

    history = np.asarray(
        history,
        dtype=float
    )

    time_index = np.arange(
        len(history)
    )

    X_train = create_fourier_features(
        time_index
    )

    penalty = np.eye(
        X_train.shape[1]
    )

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

def ets_forecast(history, horizon):

    y = np.asarray(
        history,
        dtype=float
    )

    period = 52

    if len(y) < 104:

        raise ValueError(
            "ETS requires at least 104 weeks."
        )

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

        index = t % period

        previous_level = level

        level = (
            alpha * (
                y[t] - seasonal[index]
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

        seasonal[index] = (
            gamma * (
                y[t] - level
            )
            + (1 - gamma) * seasonal[index]
        )

    predictions = []

    for step in range(horizon):

        index = (
            len(y) + step
        ) % period

        prediction = (
            level
            + (step + 1) * trend
            + seasonal[index]
        )

        predictions.append(
            max(prediction, 0)
        )

    return np.asarray(predictions)


# =====================================================
# 8. FORECAST DISPATCHER
# =====================================================

def generate_forecast(model, history, horizon):

    if model == "Seasonal Naive":

        return seasonal_naive_forecast(
            history,
            horizon
        )

    elif model == "Fourier Regression":

        return fourier_forecast(
            history,
            horizon
        )

    elif model == "ETS":

        return ets_forecast(
            history,
            horizon
        )

    else:

        raise ValueError(
            f"Unknown model: {model}"
        )


# =====================================================
# 9. PREDICTION INTERVALS
# =====================================================

def calculate_intervals(
    history,
    predictions,
    model,
    confidence=0.95
):

    history = np.asarray(
        history,
        dtype=float
    )

    # Historical in-sample residual proxy.
    # Used as an approximate uncertainty estimate.

    if model == "Seasonal Naive":

        residuals = (
            history[52:] - history[:-52]
        )

    elif model == "Fourier Regression":

        fitted = fourier_forecast(
            history,
            0
        )

        # Use one-step historical residuals
        fitted_values = []

        for i in range(52, len(history)):

            prediction = fourier_forecast(
                history[:i],
                1
            )[0]

            fitted_values.append(
                history[i] - prediction
            )

        residuals = np.asarray(
            fitted_values
        )

    else:

        residuals = (
            history[52:] - history[:-52]
        )

    residuals = residuals[
        np.isfinite(residuals)
    ]

    if len(residuals) < 10:

        residual_std = np.std(history) * 0.1

    else:

        residual_std = np.std(
            residuals,
            ddof=1
        )

    z_score = (
        1.96 if confidence == 0.95
        else 1.2816
    )

    steps = np.arange(
        1,
        len(predictions) + 1
    )

    uncertainty = (
        z_score
        * residual_std
        * np.sqrt(steps)
    )

    lower = np.maximum(
        predictions - uncertainty,
        0
    )

    upper = predictions + uncertainty

    return lower, upper


# =====================================================
# 10. FINAL FORECASTING
# =====================================================

def run_final_forecasting(df, best_models):

    results = []

    hospitals = sorted(
        df["hospital_id"].unique()
    )

    print("\nGENERATING FINAL FORECASTS")

    for hospital in hospitals:

        hospital_df = (
            df[df["hospital_id"] == hospital]
            .sort_values("week_start")
            .reset_index(drop=True)
        )

        last_date = hospital_df[
            "week_start"
        ].max()

        future_dates = pd.date_range(
            start=last_date + pd.Timedelta(days=7),
            periods=HORIZON,
            freq="7D"
        )

        for target in TARGETS:

            history = hospital_df[
                target
            ].to_numpy(dtype=float)

            selected = best_models[
                (best_models["hospital_id"] == hospital)
                & (best_models["target"] == target)
            ]

            if selected.empty:

                raise ValueError(
                    f"No selected model for {hospital} {target}"
                )

            model = selected.iloc[0]["model"]

            print(
                hospital,
                "|",
                target,
                "| Selected:",
                model
            )

            predictions = generate_forecast(
                model,
                history,
                HORIZON
            )

            lower_80, upper_80 = (
                calculate_intervals(
                    history,
                    predictions,
                    model,
                    0.80
                )
            )

            lower_95, upper_95 = (
                calculate_intervals(
                    history,
                    predictions,
                    model,
                    0.95
                )
            )

            for i in range(HORIZON):

                results.append({

                    "hospital_id": hospital,

                    "week_start": future_dates[i],

                    "target": target,

                    "selected_model": model,

                    "forecast": predictions[i],

                    "lower_80": lower_80[i],

                    "upper_80": upper_80[i],

                    "lower_95": lower_95[i],

                    "upper_95": upper_95[i]

                })

    return pd.DataFrame(results)


# =====================================================
# 11. SAVE FORECASTS
# =====================================================

def save_forecasts(forecasts):

    output_file = os.path.join(
        OUTPUT_DIR,
        "final_13_week_forecasts.csv"
    )

    forecasts.to_csv(
        output_file,
        index=False
    )

    print("\nFORECAST FILE SAVED:", output_file)


# =====================================================
# 12. MAIN
# =====================================================

def main():

    print("\n====================================")

    print("HEALTHCARE DEMAND FORECASTING")

    print("FINAL FORECASTING ENGINE")

    print("====================================")

    df = load_data()

    best_models = load_best_models()

    forecasts = run_final_forecasting(
        df,
        best_models
    )

    save_forecasts(forecasts)

    print("\nFORECAST SUMMARY")

    print(
        forecasts.groupby(
            ["hospital_id", "target"]
        )["forecast"]
        .sum()
        .round(2)
        .to_string()
    )

    print("\nTotal Forecast Records:", len(forecasts))

    print("\nFINAL FORECASTING COMPLETED")


if __name__ == "__main__":

    main()