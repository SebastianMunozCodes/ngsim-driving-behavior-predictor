from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def create_model_labels(results_df: pd.DataFrame):
    labels = []

    for _, row in results_df.iterrows():
        model = row["Model"]
        traffic = row["Traffic Features"]

        if pd.isna(traffic) or traffic == "N/A":
            labels.append(model)
        else:
            labels.append(f"{model}\n({traffic})")

    return labels

def plot_overall_regression_comparison(results_df: pd.DataFrame, output_dir: Path):
    labels = create_model_labels(results_df)

    colors = ["seagreen" if traffic == "With Traffic" else "steelblue" if traffic == "Without Traffic" else "gray" for traffic in results_df["Traffic Features"]]

    fig, ax = plt.subplots(figsize=(12, 8))

    bars = ax.barh(labels, results_df["MSE"], color=colors)

    ax.bar_label(bars, fmt="%.4f", padding=4)
    ax.invert_yaxis()

    ax.set_xlabel("Mean Squared Error ((ft/s)²)")
    ax.set_title("Overall Speed Prediction Model Comparison")
    ax.set_xlim(0, results_df["MSE"].max() * 1.15)

    ax.grid(axis="x", alpha=0.3)
    ax.set_axisbelow(True)

    fig.tight_layout()
    fig.savefig(output_dir / "overall_regression_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

def plot_overall_classification_comparison(results_df: pd.DataFrame, output_dir: Path):
    labels = create_model_labels(results_df)

    colors = []

    for _, row in results_df.iterrows():
        if row["Model"].startswith("Cluster-Enhanced"):
            colors.append("darkorange")
        elif row["Traffic Features"] == "With Traffic":
            colors.append("seagreen")
        elif row["Traffic Features"] == "Without Traffic":
            colors.append("steelblue")
        else:
            colors.append("gray")

    fig, ax = plt.subplots(figsize=(12, 8))

    bars = ax.barh(labels, results_df["F1"], color=colors)

    ax.bar_label(bars, fmt="%.4f", padding=4)
    ax.invert_yaxis()

    ax.set_xlabel("F1 Score")
    ax.set_title("Overall Lane-Change Prediction Model Comparison")
    ax.set_xlim(0, results_df["F1"].max() * 1.15)

    ax.grid(axis="x", alpha=0.3)
    ax.set_axisbelow(True)

    fig.tight_layout()
    fig.savefig(output_dir / "overall_classification_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

def plot_regression_traffic_ablation(results_df: pd.DataFrame, output_dir: Path):
    x = np.arange(len(results_df))
    width = 0.35

    fig, ax = plt.subplots(figsize=(12, 6))

    without_bars = ax.bar(x - width / 2, results_df["MSE Without Traffic"], width, label="Without Traffic", color="steelblue")
    with_bars = ax.bar(x + width / 2, results_df["MSE With Traffic"], width, label="With Traffic", color="seagreen")

    ax.bar_label(without_bars, fmt="%.2f", padding=3)
    ax.bar_label(with_bars, fmt="%.2f", padding=3)

    ax.set_xticks(x)
    ax.set_xticklabels(results_df["Model"])
    ax.set_xlabel("Regression Model")

    ax.set_ylabel("Mean Squared Error ((ft/s)²)")
    ax.set_title("Impact of Surrounding Traffic Features on Speed Prediction")

    ax.set_ylim(0, results_df["MSE Without Traffic"].max() * 1.25)

    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)

    fig.tight_layout()
    fig.savefig(output_dir / "regression_traffic_ablation.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

def plot_classification_traffic_ablation(results_df: pd.DataFrame, output_dir: Path):
    x = np.arange(len(results_df))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))

    without_bars = ax.bar(x - width / 2, results_df["F1 Without Traffic"], width, label="Without Traffic", color="steelblue")
    with_bars = ax.bar(x + width / 2, results_df["F1 With Traffic"], width, label="With Traffic", color="seagreen")

    ax.bar_label(without_bars, fmt="%.4f", padding=3)
    ax.bar_label(with_bars, fmt="%.4f", padding=3)

    ax.set_xticks(x)
    ax.set_xticklabels(results_df["Model"])
    ax.set_xlabel("Classification Model")

    ax.set_ylabel("F1 Score")
    ax.set_title("Impact of Surrounding Traffic Features on Lane-Change Prediction")

    ax.set_ylim(0, max(results_df["F1 Without Traffic"].max(), results_df["F1 With Traffic"].max()) * 1.25)

    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)

    fig.tight_layout()
    fig.savefig(output_dir / "classification_traffic_ablation.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

def plot_cluster_feature_ablation(results_df: pd.DataFrame, output_dir: Path):
    x = np.arange(len(results_df))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9, 6))

    without_bars = ax.bar(x - width / 2, results_df["F1 Without Clusters"], width, label="Without Clusters", color="seagreen")
    with_bars = ax.bar(x + width / 2, results_df["F1 With Clusters"], width, label="With Clusters", color="darkorange")

    ax.bar_label(without_bars, fmt="%.4f", padding=3)
    ax.bar_label(with_bars, fmt="%.4f", padding=3)

    ax.set_xticks(x)
    ax.set_xticklabels(results_df["Model"])
    ax.set_xlabel("Classification Model")

    ax.set_ylabel("F1 Score")
    ax.set_title("Impact of Cluster-Derived Features on Classification")

    ax.set_ylim(0, max(results_df["F1 Without Clusters"].max(), results_df["F1 With Clusters"].max()) * 1.25)

    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)

    fig.tight_layout()
    fig.savefig(output_dir / "cluster_feature_ablation.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

def generate_comparative_visualizations(comparative_results: dict, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)

    plot_overall_regression_comparison(comparative_results["regression_comparison"], output_dir)

    plot_overall_classification_comparison(comparative_results["classification_comparison"], output_dir)

    plot_regression_traffic_ablation(comparative_results["regression_traffic_ablation"], output_dir)

    plot_classification_traffic_ablation(comparative_results["classification_traffic_ablation"], output_dir)

    plot_cluster_feature_ablation(comparative_results["cluster_feature_ablation"], output_dir)

