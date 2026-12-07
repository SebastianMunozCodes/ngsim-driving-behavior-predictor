from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def plot_regression_mse(results_df: pd.DataFrame, output_dir: Path):
    labels = []
    colors = []

    for i, row in results_df.iterrows():
        if row["Model"] == "Current-Speed Baseline":
            labels.append("Baseline")
            colors.append("gray")
        else:
            labels.append(row["Model"] + "\n" + row["Traffic Features"])

            if row["Traffic Features"] == "With Traffic":
                colors.append("steelblue")
            else:
                colors.append("orange")

    plt.figure(figsize=(14, 6))

    bars = plt.bar(labels, results_df["MSE"], color=colors)

    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2, height + 0.3, f"{height:.2f}", ha="center")

    plt.title("Regression Model Mean Squared Error Comparison")
    plt.xlabel("Regression Model")
    plt.ylabel("Mean Squared Error (ft/s)²")
    plt.ylim(0, results_df["MSE"].max() * 1.15)
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(output_dir / "regression_mse_comparison.png", dpi=300)
    plt.close()

def plot_actual_vs_predicted(y_true, y_pred, output_dir: Path):
    plt.figure(figsize=(8, 8))

    plt.scatter(y_true, y_pred, alpha=0.1, s=5, color="steelblue")

    min_value = min(np.min(y_true), np.min(y_pred))
    max_value = max(np.max(y_true), np.max(y_pred))

    plt.plot([min_value, max_value], [min_value, max_value], color="red", linestyle="--", label="Perfect Prediction")

    plt.title("Actual vs. Predicted Vehicle Speed\nLinear Regression with Traffic Features")
    plt.xlabel("Actual Future Speed (ft/s)")
    plt.ylabel("Predicted Future Speed (ft/s)")
    plt.xlim(min_value, max_value)
    plt.ylim(min_value, max_value)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(output_dir / "regression_actual_vs_predicted.png", dpi=300)
    plt.close()

def plot_hyperparameter_tuning(tuning_results: dict, model_type: str, output_dir: Path):
    without_traffic = tuning_results[f"{model_type}_Without Traffic"]
    with_traffic = tuning_results[f"{model_type}_With Traffic"]

    plt.figure(figsize=(9, 6))

    plt.plot(list(without_traffic.keys()), list(without_traffic.values()), marker="o", color="orange", label="Without Traffic")

    plt.plot(list(with_traffic.keys()), list(with_traffic.values()), marker="o", color="steelblue", label="With Traffic")

    plt.xscale("log")
    plt.title(f"{model_type.capitalize()} Regression Hyperparameter Tuning")
    plt.xlabel("Alpha")
    plt.ylabel("Mean Validation MSE (ft/s)²")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(output_dir / f"{model_type}_hyperparameter_tuning.png", dpi=300)
    plt.close()

def generate_regression_visualizations(results_df: pd.DataFrame, predictions: dict, tuning_results: dict, test_df: pd.DataFrame, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)

    plot_regression_mse(results_df, output_dir)

    plot_actual_vs_predicted(test_df["target_speed_3s"], predictions["linear_With Traffic"], output_dir)

    plot_hyperparameter_tuning(tuning_results, "ridge", output_dir)

    plot_hyperparameter_tuning(tuning_results, "lasso", output_dir)

    print("Regression visualizations generated successfully.")