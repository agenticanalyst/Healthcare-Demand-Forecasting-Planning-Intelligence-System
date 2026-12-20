import os
import warnings

import pandas as pd
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")


# ==========================================
# 1. CONFIGURATION
# ==========================================

FORECAST_DIR = "data/forecasts"
REPORT_DIR = "reports/model_comparison"

os.makedirs(REPORT_DIR, exist_ok=True)

MODEL_FILES = {
    "Seasonal Naive": "seasonal_naive_metrics.csv",
    "ETS": "ets_metrics.csv",
    "Fourier Regression": "fourier_metrics.csv"
}

METRICS = [
    "MAE",
    "RMSE",
    "MAPE",
    "Bias"
]


# ==========================================
# 2. LOAD MODEL METRICS
# ==========================================

def load_model_metrics():

    print("\nLOADING MODEL METRICS")

    all_metrics = []

    for model_name, filename in MODEL_FILES.items():

        file_path = os.path.join(
            FORECAST_DIR,
            filename
        )

        if not os.path.exists(file_path):

            raise FileNotFoundError(
                f"Missing metrics file: {file_path}"
            )

        df = pd.read_csv(file_path)

        required_columns = [
            "hospital_id",
            "target",
            "MAE",
            "RMSE",
            "MAPE",
            "Bias"
        ]

        missing = [
            col for col in required_columns
            if col not in df.columns
        ]

        if missing:

            raise ValueError(
                f"{filename} is missing columns: {missing}"
            )

        df["model"] = model_name

        all_metrics.append(df)

        print(
            f"Loaded {model_name}: {len(df)} records"
        )

    combined = pd.concat(
        all_metrics,
        ignore_index=True
    )

    return combined


# ==========================================
# 3. MODEL COMPARISON
# ==========================================

def compare_models(metrics_df):

    print("\nCOMPARING FORECASTING MODELS")

    # Average performance by target and model
    overall_comparison = (
        metrics_df.groupby(
            ["target", "model"]
        )[METRICS]
        .mean()
        .reset_index()
        .sort_values(
            ["target", "MAPE"]
        )
    )

    # Best model for every hospital and target
    best_models = (
        metrics_df.sort_values(
            ["hospital_id", "target", "MAPE"]
        )
        .groupby(
            ["hospital_id", "target"],
            as_index=False
        )
        .first()
    )

    # Overall model ranking
    model_ranking = (
        metrics_df.groupby("model")[METRICS]
        .mean()
        .reset_index()
        .sort_values("MAPE")
    )

    return (
        overall_comparison,
        best_models,
        model_ranking
    )


# ==========================================
# 4. SAVE COMPARISON RESULTS
# ==========================================

def save_results(
    overall_comparison,
    best_models,
    model_ranking
):

    overall_path = os.path.join(
        REPORT_DIR,
        "overall_model_comparison.csv"
    )

    best_path = os.path.join(
        REPORT_DIR,
        "best_models_by_hospital.csv"
    )

    ranking_path = os.path.join(
        REPORT_DIR,
        "model_ranking.csv"
    )

    overall_comparison.to_csv(
        overall_path,
        index=False
    )

    best_models.to_csv(
        best_path,
        index=False
    )

    model_ranking.to_csv(
        ranking_path,
        index=False
    )

    print("\nCOMPARISON FILES SAVED")

    print(overall_path)
    print(best_path)
    print(ranking_path)


# ==========================================
# 5. VISUALIZE MODEL PERFORMANCE
# ==========================================

def create_comparison_chart(overall_comparison):

    print("\nGENERATING MODEL COMPARISON CHART")

    targets = sorted(
        overall_comparison["target"].unique()
    )

    for target in targets:

        target_data = overall_comparison[
            overall_comparison["target"] == target
        ].sort_values("MAPE")

        plt.figure(figsize=(9, 5))

        plt.bar(
            target_data["model"],
            target_data["MAPE"]
        )

        plt.title(
            f"Model Comparison - {target}"
        )

        plt.xlabel("Forecasting Model")

        plt.ylabel("MAPE (%)")

        plt.grid(
            axis="y",
            alpha=0.3
        )

        plt.tight_layout()

        chart_path = os.path.join(
            REPORT_DIR,
            f"{target}_model_comparison.png"
        )

        plt.savefig(
            chart_path,
            dpi=300
        )

        plt.close()

        print("Saved:", chart_path)


# ==========================================
# 6. DISPLAY RESULTS
# ==========================================

def display_results(
    overall_comparison,
    best_models,
    model_ranking
):

    print("\n========================================")
    print("OVERALL MODEL COMPARISON")
    print("========================================")

    print(
        overall_comparison.round(2).to_string(
            index=False
        )
    )

    print("\n========================================")
    print("BEST MODEL BY HOSPITAL AND TARGET")
    print("========================================")

    print(
        best_models[
            [
                "hospital_id",
                "target",
                "model",
                "MAE",
                "RMSE",
                "MAPE",
                "Bias"
            ]
        ].round(2).to_string(index=False)
    )

    print("\n========================================")
    print("OVERALL MODEL RANKING")
    print("========================================")

    print(
        model_ranking.round(2).to_string(
            index=False
        )
    )


# ==========================================
# 7. MAIN
# ==========================================

def main():

    print("\nMODEL COMPARISON STARTED")

    metrics_df = load_model_metrics()

    (
        overall_comparison,
        best_models,
        model_ranking
    ) = compare_models(metrics_df)

    save_results(
        overall_comparison,
        best_models,
        model_ranking
    )

    create_comparison_chart(
        overall_comparison
    )

    display_results(
        overall_comparison,
        best_models,
        model_ranking
    )

    print("\n========================================")
    print("MODEL COMPARISON COMPLETED")
    print("========================================")


if __name__ == "__main__":

    main()