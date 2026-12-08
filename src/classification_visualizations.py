from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

def plot_classification_f1(results_df: pd.DataFrame, output_dir: Path):
    models = ["Logistic Regression", "Decision Tree"]

    without_traffic = results_df[results_df["Traffic Features"] == "Without Traffic"].set_index("Model")
    with_traffic = results_df[results_df["Traffic Features"] == "With Traffic"].set_index("Model")

    x = np.arange(len(models))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))

    bars_without = ax.bar(x - width / 2, without_traffic.loc[models, "F1"], width, label="Without Traffic", color="orange")
    bars_with = ax.bar(x + width / 2, with_traffic.loc[models, "F1"], width, label="With Traffic", color="steelblue")

    ax.bar_label(bars_without, fmt="%.4f", padding=3)
    ax.bar_label(bars_with, fmt="%.4f", padding=3)

    ax.axhline(y=0, color="gray", linestyle="--", label="Majority-Class Baseline")

    ax.set_title("Classification F1-Score Comparison")
    ax.set_ylabel("F1-Score")
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylim(0, 1)
    ax.legend()

    plt.tight_layout()
    plt.savefig(output_dir / "classification_f1_comparison.png", dpi=300)
    plt.close()

def plot_precision_recall(results_df: pd.DataFrame, output_dir: Path):
    model_results = results_df[results_df["Model"] != "Majority-Class Baseline"]

    labels = model_results["Model"] + "\n" + model_results["Traffic Features"]

    x = np.arange(len(model_results))
    width = 0.35

    fig, ax = plt.subplots(figsize=(12, 6))

    precision_bars = ax.bar(x - width / 2, model_results["Precision"], width, label="Precision", color="steelblue")
    recall_bars = ax.bar(x + width / 2, model_results["Recall"], width, label="Recall", color="orange")

    ax.bar_label(precision_bars, fmt="%.4f", padding=3)
    ax.bar_label(recall_bars, fmt="%.4f", padding=3)

    ax.set_title("Classification Precision and Recall Comparison")
    ax.set_ylabel("Score")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1)
    ax.legend()

    plt.tight_layout()
    plt.savefig(output_dir / "classification_precision_recall.png", dpi=300)
    plt.close()

def plot_confusion_matrices(predictions: dict, test_df: pd.DataFrame, output_dir: Path):
    y_true = test_df["target_lane_change_3s"]

    experiments = [
        ("logistic_Without Traffic", "Logistic Regression - Without Traffic"),
        ("logistic_With Traffic", "Logistic Regression - With Traffic"),
        ("tree_Without Traffic", "Decision Tree - Without Traffic"),
        ("tree_With Traffic", "Decision Tree - With Traffic")
    ]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    for ax, (key, title) in zip(axes.flatten(), experiments):
        matrix = confusion_matrix(y_true, predictions[key], labels=[0, 1])

        display = ConfusionMatrixDisplay(confusion_matrix=matrix, display_labels=["No Lane Change", "Lane Change"])

        display.plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")

        ax.set_title(title)

    fig.suptitle("Classification Confusion Matrices", fontsize=16)

    plt.tight_layout()
    plt.savefig(output_dir / "classification_confusion_matrices.png", dpi=300)
    plt.close()

def plot_classification_tuning(tuning_results: dict, model_type: str, output_dir: Path):
    if model_type == "logistic":
        model_name = "Logistic Regression"
        parameter_name = "C"
        filename = "logistic_hyperparameter_tuning.png"
    elif model_type == "tree":
        model_name = "Decision Tree"
        parameter_name = "Maximum Depth"
        filename = "decision_tree_hyperparameter_tuning.png"
    else:
        raise ValueError("Invalid model type.")

    without_traffic = tuning_results[f"{model_type}_Without Traffic"]
    with_traffic = tuning_results[f"{model_type}_With Traffic"]

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(list(without_traffic.keys()), list(without_traffic.values()), marker="o", color="orange", label="Without Traffic")
    ax.plot(list(with_traffic.keys()), list(with_traffic.values()), marker="o", color="steelblue", label="With Traffic")

    if model_type == "logistic":
        ax.set_xscale("log")

    ax.set_xticks(list(without_traffic.keys()))
    ax.set_xticklabels([str(value) for value in without_traffic.keys()])

    ax.set_title(f"{model_name} Hyperparameter Tuning")
    ax.set_xlabel(parameter_name)
    ax.set_ylabel("Mean Validation F1-Score")
    ax.legend()
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_dir / filename, dpi=300)
    plt.close()

def plot_decision_tree_feature_importance(trained_models: dict, output_dir: Path):
    model = trained_models["tree_With Traffic"]

    importance_df = pd.DataFrame({
        "Feature": model.feature_names_in_,
        "Importance": model.feature_importances_
    })

    importance_df = importance_df.sort_values("Importance", ascending=False)

    top_features = importance_df.head(15).sort_values("Importance")

    fig, ax = plt.subplots(figsize=(10, 8))

    ax.barh(top_features["Feature"], top_features["Importance"], color="steelblue")

    ax.set_title("Decision Tree Feature Importance - With Traffic")
    ax.set_xlabel("Feature Importance")
    ax.set_ylabel("Feature")
    ax.grid(axis="x", alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_dir / "decision_tree_feature_importance.png", dpi=300)
    plt.close()

def generate_classification_visualizations(results_df: pd.DataFrame, trained_models: dict, predictions: dict, tuning_results: dict, test_df: pd.DataFrame, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)

    plot_classification_f1(results_df, output_dir)
    plot_precision_recall(results_df, output_dir)
    plot_confusion_matrices(predictions, test_df, output_dir)
    plot_classification_tuning(tuning_results, "logistic", output_dir)
    plot_classification_tuning(tuning_results, "tree", output_dir)
    plot_decision_tree_feature_importance(trained_models, output_dir)

    print("Classification visualizations generated successfully.")