from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

from src.neural_network_models import CLASSIFICATION_THRESHOLD

def plot_regression_learning_curves(training_histories: dict, output_dir: Path):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for ax, configuration in zip(axes, ["Without Traffic", "With Traffic"]):
        history = training_histories[f"neural_regression_{configuration}"]

        epochs = np.arange(1, len(history["loss"]) + 1)
        best_epoch = np.argmin(history["val_loss"]) + 1

        ax.plot(epochs, history["loss"], label="Training Loss")
        ax.plot(epochs, history["val_loss"], label="Validation Loss")
        ax.axvline(best_epoch, color="red", linestyle="--", label=f"Best Epoch: {best_epoch}")

        ax.set_title(configuration)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Standardized MSE Loss")
        ax.legend()
        ax.grid(alpha=0.3)

    fig.suptitle("Neural Network Regression Learning Curves")

    plt.tight_layout()
    plt.savefig(output_dir / "neural_regression_learning_curves.png", dpi=300, bbox_inches="tight")
    plt.close()

def plot_classification_learning_curves(training_histories: dict, output_dir: Path):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for ax, configuration in zip(axes, ["Without Traffic", "With Traffic"]):
        history = training_histories[f"neural_classification_{configuration}"]

        epochs = np.arange(1, len(history["loss"]) + 1)
        best_epoch = np.argmin(history["val_loss"]) + 1

        ax.plot(epochs, history["loss"], label="Weighted Training Loss")
        ax.plot(epochs, history["val_loss"], label="Unweighted Validation Loss")
        ax.axvline(best_epoch, color="red", linestyle="--", label=f"Best Epoch: {best_epoch}")

        ax.set_title(configuration)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Binary Cross-Entropy")
        ax.legend()
        ax.grid(alpha=0.3)

    fig.suptitle("Neural Network Classification Learning Curves")

    plt.tight_layout()
    plt.savefig(output_dir / "neural_classification_learning_curves.png", dpi=300, bbox_inches="tight")
    plt.close()

def plot_neural_regression_mse(regression_results: pd.DataFrame, output_dir: Path):
    fig, ax = plt.subplots(figsize=(8, 6))

    bars = ax.bar(regression_results["Traffic Features"], regression_results["MSE"], color=["steelblue", "darkorange"])

    ax.bar_label(bars, fmt="%.4f", padding=3)

    ax.set_title("Neural Network Regression MSE Comparison")
    ax.set_xlabel("Feature Configuration")
    ax.set_ylabel("Mean Squared Error (ft/s)²")
    ax.set_ylim(0, regression_results["MSE"].max() * 1.15)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_dir / "neural_regression_mse_comparison.png", dpi=300, bbox_inches="tight")
    plt.close()

def plot_neural_actual_vs_predicted(predictions: dict, test_df: pd.DataFrame, output_dir: Path):
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    y_true = test_df["target_speed_3s"].to_numpy()

    for ax, configuration in zip(axes, ["Without Traffic", "With Traffic"]):
        y_pred = predictions[f"neural_regression_{configuration}"]

        minimum = min(y_true.min(), y_pred.min())
        maximum = max(y_true.max(), y_pred.max())

        ax.scatter(y_true, y_pred, alpha=0.15, s=5)
        ax.plot([minimum, maximum], [minimum, maximum], color="red", linestyle="--", label="Perfect Prediction")

        ax.set_title(configuration)
        ax.set_xlabel("Actual Speed (ft/s)")
        ax.set_ylabel("Predicted Speed (ft/s)")
        ax.set_xlim(minimum, maximum)
        ax.set_ylim(minimum, maximum)
        ax.legend()
        ax.grid(alpha=0.3)

    fig.suptitle("Neural Network Actual vs. Predicted Speed")

    plt.tight_layout()
    plt.savefig(output_dir / "neural_actual_vs_predicted.png", dpi=300, bbox_inches="tight")
    plt.close()

def plot_neural_classification_f1(classification_results: pd.DataFrame, output_dir: Path):
    fig, ax = plt.subplots(figsize=(8, 6))

    bars = ax.bar(classification_results["Traffic Features"], classification_results["F1"], color=["steelblue", "darkorange"])

    ax.bar_label(bars, fmt="%.4f", padding=3)

    ax.set_title("Neural Network Classification F1 Comparison")
    ax.set_xlabel("Feature Configuration")
    ax.set_ylabel("F1 Score")
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_dir / "neural_classification_f1_comparison.png", dpi=300, bbox_inches="tight")
    plt.close()

def plot_neural_precision_recall(classification_results: pd.DataFrame, output_dir: Path):
    fig, ax = plt.subplots(figsize=(9, 6))

    x = np.arange(len(classification_results))
    width = 0.35

    precision_bars = ax.bar(x - width / 2, classification_results["Precision"], width, label="Precision", color="steelblue")
    recall_bars = ax.bar(x + width / 2, classification_results["Recall"], width, label="Recall", color="darkorange")

    ax.bar_label(precision_bars, fmt="%.4f", padding=3)
    ax.bar_label(recall_bars, fmt="%.4f", padding=3)

    ax.set_title("Neural Network Precision and Recall Comparison")
    ax.set_xlabel("Feature Configuration")
    ax.set_ylabel("Score")
    ax.set_xticks(x)
    ax.set_xticklabels(classification_results["Traffic Features"])
    ax.set_ylim(0, 1.1)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_dir / "neural_classification_precision_recall.png", dpi=300, bbox_inches="tight")
    plt.close()

def plot_neural_confusion_matrices(predictions: dict, test_df: pd.DataFrame, output_dir: Path):
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    y_true = test_df["target_lane_change_3s"].to_numpy()

    for ax, configuration in zip(axes, ["Without Traffic", "With Traffic"]):
        y_pred = predictions[f"neural_classification_{configuration}"]

        matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])

        display = ConfusionMatrixDisplay(confusion_matrix=matrix, display_labels=["No Lane Change", "Lane Change"])

        display.plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")

        ax.set_title(configuration)

    fig.suptitle("Neural Network Classification Confusion Matrices")

    plt.tight_layout()
    plt.savefig(output_dir / "neural_classification_confusion_matrices.png", dpi=300, bbox_inches="tight")
    plt.close()

def plot_neural_score_distribution(classification_probabilities: dict, test_df: pd.DataFrame, output_dir: Path):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    y_true = test_df["target_lane_change_3s"].to_numpy()
    bins = np.linspace(0, 1, 41)

    for ax, configuration in zip(axes, ["Without Traffic", "With Traffic"]):
        scores = classification_probabilities[f"neural_classification_{configuration}"]

        ax.hist(scores[y_true == 0], bins=bins, density=True, alpha=0.5, label="No Lane Change", color="steelblue")
        ax.hist(scores[y_true == 1], bins=bins, density=True, alpha=0.5, label="Lane Change", color="darkorange")

        ax.axvline(CLASSIFICATION_THRESHOLD, color="red", linestyle="--", label="Classification Threshold")

        ax.set_title(configuration)
        ax.set_xlabel("Predicted Lane-Change Score")
        ax.set_ylabel("Density")
        ax.set_xlim(0, 1)
        ax.legend()
        ax.grid(alpha=0.3)

    fig.suptitle("Neural Network Classification Score Distribution")

    plt.tight_layout()
    plt.savefig(output_dir / "neural_classification_score_distribution.png", dpi=300, bbox_inches="tight")
    plt.close()

def generate_neural_network_visualizations(neural_network_results: dict, test_df: pd.DataFrame, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)

    plot_regression_learning_curves(neural_network_results["training_histories"], output_dir)

    plot_classification_learning_curves(neural_network_results["training_histories"], output_dir)

    plot_neural_regression_mse(neural_network_results["regression_results"], output_dir)

    plot_neural_actual_vs_predicted(neural_network_results["predictions"], test_df, output_dir)

    plot_neural_classification_f1(neural_network_results["classification_results"], output_dir)

    plot_neural_precision_recall(neural_network_results["classification_results"], output_dir)

    plot_neural_confusion_matrices(neural_network_results["predictions"], test_df, output_dir)

    plot_neural_score_distribution(neural_network_results["classification_probabilities"], test_df, output_dir)
