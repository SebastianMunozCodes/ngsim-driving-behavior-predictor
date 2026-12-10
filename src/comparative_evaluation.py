from pathlib import Path

import pandas as pd


def load_experimental_results(results_dir: Path):
    return {
        "regression": pd.read_csv(results_dir / "regression/regression_results.csv"),
        "classification": pd.read_csv(results_dir / "classification/classification_results.csv"),
        "cluster_classification": pd.read_csv(results_dir / "clustering/cluster_classification_results.csv"),
        "clustering_comparison": pd.read_csv(results_dir / "clustering/clustering_algorithm_comparison.csv"),
        "neural_regression": pd.read_csv(results_dir / "neural_networks/neural_regression_results.csv"),
        "neural_classification": pd.read_csv(results_dir / "neural_networks/neural_classification_results.csv")
    }

def compare_regression_models(experimental_results: dict):
    columns = ["Model", "Traffic Features", "MSE", "R2"]

    regression_results = experimental_results["regression"][columns].copy()
    neural_results = experimental_results["neural_regression"][columns].copy()

    comparison = pd.concat([regression_results, neural_results], ignore_index=True)

    comparison["Traffic Features"] = comparison["Traffic Features"].fillna("N/A")

    baseline_mse = comparison.loc[comparison["Model"] == "Current-Speed Baseline", "MSE"].iloc[0]

    comparison["MSE Reduction vs Baseline (%)"] = (baseline_mse - comparison["MSE"]) / baseline_mse * 100

    comparison = comparison.sort_values("MSE").reset_index(drop=True)

    comparison.insert(0, "Rank", comparison["MSE"].rank(method="min", ascending=True).astype(int))

    return comparison

def compare_classification_models(experimental_results: dict):
    columns = ["Model", "Traffic Features", "Accuracy", "Precision", "Recall", "F1"]

    classification_results = experimental_results["classification"][columns].copy()
    cluster_results = experimental_results["cluster_classification"][columns].copy()
    neural_results = experimental_results["neural_classification"][columns].copy()

    cluster_results["Model"] = "Cluster-Enhanced " + cluster_results["Model"]

    comparison = pd.concat([classification_results, cluster_results, neural_results], ignore_index=True)

    comparison["Traffic Features"] = comparison["Traffic Features"].fillna("N/A")

    comparison = comparison.sort_values("F1", ascending=False).reset_index(drop=True)

    comparison.insert(0, "Rank", comparison["F1"].rank(method="min", ascending=False).astype(int))

    return comparison

def analyze_regression_traffic_ablation(regression_comparison: pd.DataFrame):
    records = []

    models = ["Linear Regression", "Ridge Regression", "Lasso Regression", "Neural Network"]

    for model in models:
        model_results = regression_comparison[regression_comparison["Model"] == model]

        without_traffic = model_results[model_results["Traffic Features"] == "Without Traffic"].iloc[0]
        with_traffic = model_results[model_results["Traffic Features"] == "With Traffic"].iloc[0]

        mse_reduction = without_traffic["MSE"] - with_traffic["MSE"]
        mse_reduction_percentage = mse_reduction / without_traffic["MSE"] * 100

        records.append({
            "Model": model,
            "MSE Without Traffic": without_traffic["MSE"],
            "MSE With Traffic": with_traffic["MSE"],
            "MSE Reduction": mse_reduction,
            "MSE Reduction (%)": mse_reduction_percentage,
            "R2 Without Traffic": without_traffic["R2"],
            "R2 With Traffic": with_traffic["R2"],
            "R2 Improvement": with_traffic["R2"] - without_traffic["R2"]
        })

    return pd.DataFrame(records)

def analyze_classification_traffic_ablation(classification_comparison: pd.DataFrame):
    records = []

    models = ["Logistic Regression", "Decision Tree", "Neural Network"]

    for model in models:
        model_results = classification_comparison[classification_comparison["Model"] == model]

        without_traffic = model_results[model_results["Traffic Features"] == "Without Traffic"].iloc[0]
        with_traffic = model_results[model_results["Traffic Features"] == "With Traffic"].iloc[0]

        f1_improvement = with_traffic["F1"] - without_traffic["F1"]

        f1_improvement_percentage = f1_improvement / without_traffic["F1"] * 100 if without_traffic["F1"] != 0 else float("nan")

        records.append({
            "Model": model,
            "F1 Without Traffic": without_traffic["F1"],
            "F1 With Traffic": with_traffic["F1"],
            "F1 Improvement": f1_improvement,
            "F1 Improvement (%)": f1_improvement_percentage,
            "Precision Without Traffic": without_traffic["Precision"],
            "Precision With Traffic": with_traffic["Precision"],
            "Recall Without Traffic": without_traffic["Recall"],
            "Recall With Traffic": with_traffic["Recall"]
        })

    return pd.DataFrame(records)

def analyze_cluster_feature_ablation(classification_comparison: pd.DataFrame):
    records = []

    models = ["Logistic Regression", "Decision Tree"]

    for model in models:
        without_clusters = classification_comparison[(classification_comparison["Model"] == model) & (classification_comparison["Traffic Features"] == "With Traffic")].iloc[0]

        with_clusters = classification_comparison[classification_comparison["Model"] == f"Cluster-Enhanced {model}"].iloc[0]

        f1_improvement = with_clusters["F1"] - without_clusters["F1"]

        f1_improvement_percentage = f1_improvement / without_clusters["F1"] * 100 if without_clusters["F1"] != 0 else float("nan")

        records.append({
            "Model": model,
            "F1 Without Clusters": without_clusters["F1"],
            "F1 With Clusters": with_clusters["F1"],
            "F1 Improvement": f1_improvement,
            "F1 Improvement (%)": f1_improvement_percentage,
            "Precision Without Clusters": without_clusters["Precision"],
            "Precision With Clusters": with_clusters["Precision"],
            "Recall Without Clusters": without_clusters["Recall"],
            "Recall With Clusters": with_clusters["Recall"]
        })

    return pd.DataFrame(records)

def summarize_clustering_comparison(experimental_results: dict):
    comparison = experimental_results["clustering_comparison"]

    best_kmeans = comparison.loc[comparison["K-Means Silhouette"].idxmax()]
    best_hierarchical = comparison.loc[comparison["Hierarchical Silhouette"].idxmax()]

    return pd.DataFrame([
        {
            "Algorithm": "K-Means",
            "Best K": int(best_kmeans["K"]),
            "Silhouette Score": best_kmeans["K-Means Silhouette"]
        },
        {
            "Algorithm": "Hierarchical",
            "Best K": int(best_hierarchical["K"]),
            "Silhouette Score": best_hierarchical["Hierarchical Silhouette"]
        }
    ])

def run_comparative_evaluation(results_dir: Path):
    experimental_results = load_experimental_results(results_dir)

    regression_comparison = compare_regression_models(experimental_results)
    classification_comparison = compare_classification_models(experimental_results)

    regression_traffic_ablation = analyze_regression_traffic_ablation(regression_comparison)
    classification_traffic_ablation = analyze_classification_traffic_ablation(classification_comparison)

    cluster_feature_ablation = analyze_cluster_feature_ablation(classification_comparison)

    clustering_summary = summarize_clustering_comparison(experimental_results)

    return {
        "regression_comparison": regression_comparison,
        "classification_comparison": classification_comparison,
        "regression_traffic_ablation": regression_traffic_ablation,
        "classification_traffic_ablation": classification_traffic_ablation,
        "cluster_feature_ablation": cluster_feature_ablation,
        "clustering_summary": clustering_summary
    }

def export_comparative_results(comparative_results: dict, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)

    filenames = {
        "regression_comparison": "overall_regression_comparison.csv",
        "classification_comparison": "overall_classification_comparison.csv",
        "regression_traffic_ablation": "regression_traffic_ablation.csv",
        "classification_traffic_ablation": "classification_traffic_ablation.csv",
        "cluster_feature_ablation": "cluster_feature_ablation.csv",
        "clustering_summary": "clustering_summary.csv"
    }

    for key, filename in filenames.items():
        comparative_results[key].to_csv(output_dir / filename, index=False)

