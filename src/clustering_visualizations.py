from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from scipy.cluster.hierarchy import dendrogram
from src.clustering_models import CLUSTERING_FEATURES, RANDOM_STATE

def plot_kmeans_elbow(tuning_results: pd.DataFrame, best_k: int, output_dir: Path):
    plt.figure(figsize=(10, 6))

    plt.plot(tuning_results["K"], tuning_results["Average Loss"], marker="o", color="steelblue")

    plt.axvline(x=best_k, color="red", linestyle="--", label=f"Selected K = {best_k}")

    plt.xlabel("Number of Clusters (K)")
    plt.ylabel("Average Clustering Loss")
    plt.title("K-Means Elbow Method")
    plt.xticks(tuning_results["K"])
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(output_dir / "kmeans_elbow.png", dpi=300)
    plt.close()

def plot_kmeans_silhouette(tuning_results: pd.DataFrame, best_k: int, output_dir: Path):
    plt.figure(figsize=(10, 6))

    plt.plot(tuning_results["K"], tuning_results["Silhouette Score"], marker="o", color="steelblue")

    plt.axvline(x=best_k, color="red", linestyle="--", label=f"Selected K = {best_k}")

    plt.xlabel("Number of Clusters (K)")
    plt.ylabel("Silhouette Score")
    plt.title("K-Means Silhouette Score by Cluster Count")
    plt.xticks(tuning_results["K"])
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(output_dir / "kmeans_silhouette.png", dpi=300)
    plt.close()

def plot_cluster_scatter(df: pd.DataFrame, algorithm: str, output_dir: Path):
    sample_size = min(5000, len(df))

    sampled_df = df.sample(n=sample_size, random_state=RANDOM_STATE)

    plt.figure(figsize=(10, 6))

    for cluster in sorted(sampled_df["Cluster"].unique()):
        cluster_df = sampled_df[sampled_df["Cluster"] == cluster]

        plt.scatter(cluster_df["v_Vel"], cluster_df["v_Acc"], s=10, alpha=0.4, label=f"Cluster {cluster}")

    plt.xlabel("Vehicle Speed (ft/s)")
    plt.ylabel("Vehicle Acceleration (ft/s²)")
    plt.title(f"{algorithm} Driving Behavior Clusters")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    filename = algorithm.lower().replace(" ", "_").replace("-", "")

    plt.savefig(output_dir / f"{filename}_cluster_scatter.png", dpi=300)
    plt.close()

def plot_cluster_distribution(profiles: pd.DataFrame, algorithm: str, output_dir: Path):
    plt.figure(figsize=(10, 6))

    clusters = profiles["Cluster"].astype(str)
    proportions = profiles["Proportion"] * 100

    bars = plt.bar(clusters, proportions, color="steelblue", edgecolor="black")

    plt.bar_label(bars, fmt="%.2f%%", padding=3)

    plt.xlabel("Cluster")
    plt.ylabel("Percentage of Observations")
    plt.title(f"{algorithm} Cluster Population Distribution")
    plt.ylim(0, 100)
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    filename = algorithm.lower().replace(" ", "_").replace("-", "")

    plt.savefig(output_dir / f"{filename}_cluster_distribution.png", dpi=300)
    plt.close()

def plot_cluster_heatmap(profiles: pd.DataFrame, scaler, algorithm: str, output_dir: Path):
    feature_means = profiles[CLUSTERING_FEATURES]

    standardized_means = scaler.transform(feature_means)

    color_limit = max(np.abs(standardized_means).max(), 1)

    fig, ax = plt.subplots(figsize=(14, 5))

    heatmap = ax.imshow(standardized_means, cmap="coolwarm", aspect="auto", vmin=-color_limit, vmax=color_limit)

    ax.set_xticks(range(len(CLUSTERING_FEATURES)))
    ax.set_xticklabels(CLUSTERING_FEATURES, rotation=45, ha="right")

    ax.set_yticks(range(len(profiles)))
    ax.set_yticklabels([f"Cluster {cluster}" for cluster in profiles["Cluster"]])

    for i in range(len(profiles)):
        for j in range(len(CLUSTERING_FEATURES)):
            ax.text(j, i, f"{standardized_means[i, j]:.2f}", ha="center", va="center", color="black")

    fig.colorbar(heatmap, ax=ax, label="Standardized Feature Mean")

    ax.set_title(f"{algorithm} Cluster Characteristics")

    plt.tight_layout()

    filename = algorithm.lower().replace(" ", "_").replace("-", "")

    plt.savefig(output_dir / f"{filename}_cluster_heatmap.png", dpi=300)
    plt.close()

def plot_hierarchical_dendrogram(linkage_matrix, best_k: int, output_dir: Path):
    plt.figure(figsize=(14, 7))

    # Calculate the cut height for the selected number of clusters
    lower_distance = linkage_matrix[-best_k, 2]
    upper_distance = linkage_matrix[-best_k + 1, 2]
    cut_height = (lower_distance + upper_distance) / 2

    dendrogram(linkage_matrix, truncate_mode="lastp", p=30, show_leaf_counts=True, color_threshold=cut_height, above_threshold_color="gray")

    plt.axhline(y=cut_height, color="red", linestyle="--", linewidth=1.5, label=f"Selected K = {best_k}")

    plt.xlabel("Observations or Merged Clusters")
    plt.ylabel("Ward Linkage Distance")
    plt.title(f"Hierarchical Clustering Dendrogram (K = {best_k})")
    plt.legend()
    plt.tight_layout()

    plt.savefig(output_dir / "hierarchical_dendrogram.png", dpi=300)
    plt.close()

def plot_clustering_comparison(comparison_results: pd.DataFrame, output_dir: Path):
    plt.figure(figsize=(10, 6))

    plt.plot(comparison_results["K"], comparison_results["K-Means Silhouette"], marker="o", color="steelblue", label="K-Means")

    plt.plot(comparison_results["K"], comparison_results["Hierarchical Silhouette"], marker="s", color="darkorange", label="Hierarchical")

    plt.xlabel("Number of Clusters (K)")
    plt.ylabel("Silhouette Score")
    plt.title("K-Means vs. Hierarchical Clustering")
    plt.xticks(comparison_results["K"])
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(output_dir / "clustering_algorithm_comparison.png", dpi=300)
    plt.close()

def plot_cluster_classification_comparison(classification_results: pd.DataFrame, cluster_results: pd.DataFrame, output_dir: Path):
    models = ["Logistic Regression", "Decision Tree"]

    without_clusters = []
    with_clusters = []

    for model in models:
        baseline_f1 = classification_results.loc[(classification_results["Model"] == model) & (classification_results["Traffic Features"] == "With Traffic"), "F1"].iloc[0]

        cluster_f1 = cluster_results.loc[cluster_results["Model"] == model, "F1"].iloc[0]

        without_clusters.append(baseline_f1)
        with_clusters.append(cluster_f1)

    x = np.arange(len(models))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))

    bars1 = ax.bar(x - width / 2, without_clusters, width, label="Without Clusters", color="darkorange")

    bars2 = ax.bar(x + width / 2, with_clusters, width, label="With Clusters", color="steelblue")

    ax.bar_label(bars1, fmt="%.4f", padding=3)
    ax.bar_label(bars2, fmt="%.4f", padding=3)

    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylabel("F1-Score")
    ax.set_title("Effect of Cluster Membership on Lane-Change Classification")
    ax.set_ylim(0, 1)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()

    plt.savefig(output_dir / "cluster_classification_comparison.png", dpi=300)
    plt.close()

def generate_clustering_visualizations(clustering_results: dict, classification_results: pd.DataFrame, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)

    plot_kmeans_elbow(clustering_results["kmeans_tuning_results"], clustering_results["best_k"], output_dir)

    plot_kmeans_silhouette(clustering_results["kmeans_tuning_results"], clustering_results["best_k"], output_dir)

    plot_cluster_scatter(clustering_results["kmeans_train_df"], "K-Means", output_dir)

    plot_cluster_scatter(clustering_results["hierarchical_df"], "Hierarchical", output_dir)

    plot_cluster_distribution(clustering_results["kmeans_train_profiles"], "K-Means", output_dir)

    plot_cluster_distribution(clustering_results["hierarchical_profiles"], "Hierarchical", output_dir)

    plot_cluster_heatmap(clustering_results["kmeans_train_profiles"], clustering_results["clustering_scaler"], "K-Means", output_dir)

    plot_cluster_heatmap(clustering_results["hierarchical_profiles"], clustering_results["clustering_scaler"], "Hierarchical", output_dir)

    plot_hierarchical_dendrogram(clustering_results["linkage_matrix"], clustering_results["best_hierarchical_k"], output_dir)

    plot_clustering_comparison(clustering_results["comparison_results"], output_dir)

    plot_cluster_classification_comparison(classification_results, clustering_results["classification_results"], output_dir)

