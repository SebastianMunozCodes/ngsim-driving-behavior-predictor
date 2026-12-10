from pathlib import Path
import pandas as pd

from src.data_loader import load_data
from src.preprocessing import preprocess_data
from src.target_construction import construct_targets
from src.feature_engineering import engineer_features
from src.dataset_preparation import split_dataset

from src.regression_models import run_regression_experiments
from src.regression_visualizations import generate_regression_visualizations

from src.classification_models import run_classification_experiments
from src.classification_visualizations import generate_classification_visualizations

from src.clustering_models import run_clustering_experiments
from src.clustering_visualizations import generate_clustering_visualizations

from src.comparative_evaluation import run_comparative_evaluation, export_comparative_results
from src.comparative_visualizations import generate_comparative_visualizations

def prepare_experiment_data(project_root: Path):
    """Load, preprocess, label, engineer features, and split the dataset."""

    raw_data_path = project_root / "data" / "raw" / "ngsim_us101.csv"
    processed_data_path = project_root / "data" / "processed" / "ngsim_us101_cleaned.csv"
    labeled_data_path = project_root / "data" / "processed" / "ngsim_us101_labeled.csv"

    processed_data_path.parent.mkdir(parents=True, exist_ok=True)

    if not raw_data_path.exists():
        raise FileNotFoundError(f"Raw dataset not found: {raw_data_path}")

    print("\n" + "=" * 80)
    print("DATA PREPARATION")
    print("=" * 80)

    # Load raw dataset
    print("\nLoading raw dataset...")
    df = load_data(raw_data_path)
    print("Raw dataset shape:", df.shape)

    # Preprocess and export cleaned dataset
    print("\nPreprocessing dataset...")
    df = preprocess_data(df)
    df.to_csv(processed_data_path, index=False)

    cleaned_df = load_data(processed_data_path)

    print("Cleaned dataset shape:", cleaned_df.shape)
    print("Unique vehicles:", cleaned_df["Vehicle_ID"].nunique())
    print("Missing values:", cleaned_df.isna().sum().sum())

    # Construct and export prediction targets
    print("\nConstructing prediction targets...")
    labeled_df = construct_targets(cleaned_df)
    labeled_df.to_csv(labeled_data_path, index=False)

    print("Labeled dataset shape:", labeled_df.shape)
    print("Observations removed:", len(cleaned_df) - len(labeled_df))

    # Engineer predictive features
    print("\nEngineering features...")
    featured_df = engineer_features(cleaned_df)

    print("Feature-engineered dataset shape:", featured_df.shape)
    print("Engineered features:", featured_df.shape[1] - cleaned_df.shape[1])

    # Combine engineered features with prediction targets
    final_df = featured_df.merge(
        labeled_df[["Vehicle_ID", "Global_Time", "target_speed_3s", "target_lane_change_3s"]],
        on=["Vehicle_ID", "Global_Time"],
        how="inner",
        validate="one_to_one"
    )

    # Verify final dataset
    print("\nFinal Dataset Summary:")
    print("Shape:", final_df.shape)
    print("Unique vehicles:", final_df["Vehicle_ID"].nunique())
    print("Observations removed:", len(cleaned_df) - len(final_df))
    print("Missing values:", final_df.isna().sum().sum())
    print("Duplicate observations:", final_df.duplicated(subset=["Vehicle_ID", "Global_Time"]).sum())

    print("\nClassification Target Distribution:")
    print(final_df["target_lane_change_3s"].value_counts())

    print("\nClassification Target Proportions:")
    print(final_df["target_lane_change_3s"].value_counts(normalize=True))

    # Split dataset by vehicle
    print("\nSplitting dataset into training and testing sets...")
    train_df, test_df = split_dataset(final_df)

    train_vehicles = set(train_df["Vehicle_ID"])
    test_vehicles = set(test_df["Vehicle_ID"])

    overlapping_vehicles = train_vehicles.intersection(test_vehicles)

    # Verify training and testing separation
    if overlapping_vehicles:
        raise ValueError("Vehicle overlap detected between training and testing sets.")

    if len(train_df) + len(test_df) != len(final_df):
        raise ValueError("Training and testing sets do not account for all observations.")

    print("\nDataset Split Summary:")
    print("Training observations:", len(train_df))
    print("Testing observations:", len(test_df))
    print("Training vehicles:", len(train_vehicles))
    print("Testing vehicles:", len(test_vehicles))
    print("Overlapping vehicles:", len(overlapping_vehicles))

    print("\nData preparation completed successfully.")

    return train_df, test_df

def execute_regression(train_df: pd.DataFrame, test_df: pd.DataFrame, results_dir: Path, visualizations_dir: Path):
    """Execute regression experiments and export results and visualizations."""

    regression_results_dir = results_dir / "regression"
    regression_visualizations_dir = visualizations_dir / "regression"

    regression_results_dir.mkdir(parents=True, exist_ok=True)
    regression_visualizations_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 80)
    print("REGRESSION EXPERIMENTS")
    print("=" * 80)

    # Run regression experiments
    regression_results, regression_models, regression_predictions, regression_tuning_results = run_regression_experiments(train_df, test_df)

    # Display regression results
    print("\nRegression Experiment Results:")
    print(regression_results.to_string(index=False))

    # Display hyperparameter tuning results
    print("\nRegression Hyperparameter Tuning Results:")

    for experiment, scores in regression_tuning_results.items():
        print(f"\n{experiment}:")

        for alpha, mse in scores.items():
            print(f"Alpha: {alpha}, Mean Validation MSE: {mse:.6f}")

    # Display experiment summary
    print("\nRegression Experiment Summary:")
    print("Completed experiments:", len(regression_results))
    print("Trained regression models:", len(regression_models))
    print("Prediction sets:", len(regression_predictions))
    print("Hyperparameter tuning experiments:", len(regression_tuning_results))

    # Export regression results
    print("\nExporting regression results...")

    regression_results.to_csv(regression_results_dir / "regression_results.csv", index=False)

    # Export hyperparameter tuning results
    tuning_records = []

    for experiment, scores in regression_tuning_results.items():
        for alpha, mse in scores.items():
            tuning_records.append({
                "Experiment": experiment,
                "Alpha": alpha,
                "Mean Validation MSE": mse
            })

    regression_tuning_df = pd.DataFrame(tuning_records)
    regression_tuning_df.to_csv(regression_results_dir / "regression_tuning_results.csv", index=False)

    # Export regression predictions
    regression_predictions_df = test_df[["Vehicle_ID", "Global_Time", "target_speed_3s"]].copy()

    for name, predictions in regression_predictions.items():
        if len(predictions) != len(test_df):
            raise ValueError(f"Incorrect prediction count for {name}.")

        regression_predictions_df[name] = predictions

    regression_predictions_df.to_csv(regression_results_dir / "regression_predictions.csv", index=False)

    # Generate regression visualizations
    print("\nGenerating regression visualizations...")

    generate_regression_visualizations(regression_results, regression_predictions, regression_tuning_results, test_df, regression_visualizations_dir)

    print("\nRegression experiments completed successfully.")

    return regression_results

def execute_classification(train_df: pd.DataFrame, test_df: pd.DataFrame, results_dir: Path, visualizations_dir: Path):
    """Execute classification experiments and export results and visualizations."""

    classification_results_dir = results_dir / "classification"
    classification_visualizations_dir = visualizations_dir / "classification"

    classification_results_dir.mkdir(parents=True, exist_ok=True)
    classification_visualizations_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 80)
    print("CLASSIFICATION EXPERIMENTS")
    print("=" * 80)

    # Run classification experiments
    classification_results, classification_models, classification_predictions, classification_tuning_results = run_classification_experiments(train_df, test_df)

    # Display classification results
    print("\nClassification Experiment Results:")
    print(classification_results.to_string(index=False))

    # Display hyperparameter tuning results
    print("\nClassification Hyperparameter Tuning Results:")

    for experiment, scores in classification_tuning_results.items():
        print(f"\n{experiment}:")

        for parameter, f1 in scores.items():
            print(f"Parameter: {parameter}, Mean Validation F1: {f1:.6f}")

    # Display experiment summary
    print("\nClassification Experiment Summary:")
    print("Completed experiments:", len(classification_results))
    print("Trained classification models:", len(classification_models))
    print("Prediction sets:", len(classification_predictions))
    print("Hyperparameter tuning experiments:", len(classification_tuning_results))

    # Export classification results
    print("\nExporting classification results...")

    classification_results.to_csv(classification_results_dir / "classification_results.csv", index=False)

    # Export hyperparameter tuning results
    tuning_records = []

    for experiment, scores in classification_tuning_results.items():
        for parameter, f1 in scores.items():
            tuning_records.append({
                "Experiment": experiment,
                "Hyperparameter": "C" if experiment.startswith("logistic") else "max_depth",
                "Value": parameter,
                "Mean Validation F1": f1
            })

    classification_tuning_df = pd.DataFrame(tuning_records)
    classification_tuning_df.to_csv(classification_results_dir / "classification_tuning_results.csv", index=False)

    # Export classification predictions
    classification_predictions_df = test_df[["Vehicle_ID", "Global_Time", "target_lane_change_3s"]].copy()

    for name, predictions in classification_predictions.items():
        if len(predictions) != len(test_df):
            raise ValueError(f"Incorrect prediction count for {name}.")

        classification_predictions_df[name] = predictions

    classification_predictions_df.to_csv(classification_results_dir / "classification_predictions.csv", index=False)

    # Export Decision Tree feature importance
    importance_records = []

    for configuration in ["Without Traffic", "With Traffic"]:
        model = classification_models[f"tree_{configuration}"]

        for feature, importance in zip(model.feature_names_in_, model.feature_importances_):
            importance_records.append({
                "Traffic Features": configuration,
                "Feature": feature,
                "Importance": importance
            })

    importance_df = pd.DataFrame(importance_records)
    importance_df = importance_df.sort_values(["Traffic Features", "Importance"], ascending=[True, False])
    importance_df.to_csv(classification_results_dir / "decision_tree_feature_importance.csv", index=False)

    # Generate classification visualizations
    print("\nGenerating classification visualizations...")

    generate_classification_visualizations(classification_results, classification_models, classification_predictions, classification_tuning_results, test_df, classification_visualizations_dir)

    print("\nClassification experiments completed successfully.")

    return classification_results

def execute_clustering(train_df: pd.DataFrame, test_df: pd.DataFrame, results_dir: Path, visualizations_dir: Path):
    """Execute clustering experiments and export results and visualizations."""

    clustering_results_dir = results_dir / "clustering"
    clustering_visualizations_dir = visualizations_dir / "clustering"

    clustering_results_dir.mkdir(parents=True, exist_ok=True)
    clustering_visualizations_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 80)
    print("UNSUPERVISED LEARNING EXPERIMENTS")
    print("=" * 80)

    # Run clustering experiments
    clustering_results = run_clustering_experiments(train_df, test_df)

    # Display K-Means results
    print("\nK-Means Tuning Results:")
    print(clustering_results["kmeans_tuning_results"].to_string(index=False))

    print("\nOptimal K-Means Cluster Count:")
    print(clustering_results["best_k"])

    print("\nK-Means Training Cluster Profiles:")
    print(clustering_results["kmeans_train_profiles"].to_string(index=False))

    print("\nK-Means Testing Cluster Profiles:")
    print(clustering_results["kmeans_test_profiles"].to_string(index=False))

    print("\nK-Means Cluster Centroids:")
    print(clustering_results["kmeans_centroids"].to_string(index=False))

    print("\nK-Means Testing Metrics:")

    for metric, value in clustering_results["kmeans_test_metrics"].items():
        print(f"{metric}: {value:.6f}")

    # Display hierarchical clustering results
    print("\nHierarchical Clustering Tuning Results:")
    print(clustering_results["hierarchical_tuning_results"].to_string(index=False))

    print("\nOptimal Hierarchical Cluster Count:")
    print(clustering_results["best_hierarchical_k"])

    print("\nHierarchical Cluster Profiles:")
    print(clustering_results["hierarchical_profiles"].to_string(index=False))

    # Display clustering algorithm comparison
    print("\nClustering Algorithm Comparison:")
    print(clustering_results["comparison_results"].to_string(index=False))

    # Display cluster-enhanced classification results
    print("\nCluster-Enhanced Classification Results:")
    print(clustering_results["classification_results"].to_string(index=False))

    print("\nCluster-Enhanced Classification Hyperparameter Tuning:")

    for experiment, scores in clustering_results["classification_tuning_results"].items():
        print(f"\n{experiment}:")

        for parameter, score in scores.items():
            print(f"Parameter: {parameter}, Mean Validation F1: {score:.6f}")

    print("\nSelected Cluster Counts Across Cross-Validation Folds:")
    print(clustering_results["selected_clusters"])

    print(f"\nTotal Clustering Execution Time: {clustering_results['total_time']:.2f} seconds")

    # Export clustering results
    print("\nExporting clustering results...")

    clustering_results["kmeans_tuning_results"].to_csv(clustering_results_dir / "kmeans_tuning_results.csv", index=False)
    clustering_results["kmeans_train_profiles"].to_csv(clustering_results_dir / "kmeans_train_profiles.csv", index=False)
    clustering_results["kmeans_test_profiles"].to_csv(clustering_results_dir / "kmeans_test_profiles.csv", index=False)
    clustering_results["kmeans_centroids"].to_csv(clustering_results_dir / "kmeans_centroids.csv", index=False)
    clustering_results["hierarchical_tuning_results"].to_csv(clustering_results_dir / "hierarchical_tuning_results.csv", index=False)
    clustering_results["hierarchical_profiles"].to_csv(clustering_results_dir / "hierarchical_cluster_profiles.csv", index=False)
    clustering_results["comparison_results"].to_csv(clustering_results_dir / "clustering_algorithm_comparison.csv", index=False)
    clustering_results["classification_results"].to_csv(clustering_results_dir / "cluster_classification_results.csv", index=False)

    # Export K-Means testing metrics
    kmeans_test_metrics_df = pd.DataFrame([clustering_results["kmeans_test_metrics"]])
    kmeans_test_metrics_df.insert(0, "K", clustering_results["best_k"])
    kmeans_test_metrics_df.to_csv(clustering_results_dir / "kmeans_test_metrics.csv", index=False)

    # Export cluster-enhanced classification tuning results
    tuning_records = []

    for experiment, scores in clustering_results["classification_tuning_results"].items():
        for parameter, f1 in scores.items():
            tuning_records.append({
                "Experiment": experiment,
                "Hyperparameter": "C" if experiment.startswith("logistic") else "max_depth",
                "Value": parameter,
                "Mean Validation F1": f1
            })

    cluster_classification_tuning_df = pd.DataFrame(tuning_records)
    cluster_classification_tuning_df.to_csv(clustering_results_dir / "cluster_classification_tuning_results.csv", index=False)

    # Export selected cluster counts across cross-validation folds
    selected_clusters_df = pd.DataFrame({
        "Fold": range(1, len(clustering_results["selected_clusters"]) + 1),
        "K": clustering_results["selected_clusters"]
    })

    selected_clusters_df.to_csv(clustering_results_dir / "clustering_cv_selected_k.csv", index=False)

    # Export cluster-enhanced classification predictions
    cluster_predictions_df = test_df[["Vehicle_ID", "Global_Time", "target_lane_change_3s"]].copy()

    for name, predictions in clustering_results["classification_predictions"].items():
        if len(predictions) != len(test_df):
            raise ValueError(f"Incorrect prediction count for {name}.")

        cluster_predictions_df[name] = predictions

    cluster_predictions_df.to_csv(clustering_results_dir / "cluster_classification_predictions.csv", index=False)

    # Export cluster-enhanced Decision Tree feature importance
    model = clustering_results["classification_models"]["tree_With Clusters"]

    importance_df = pd.DataFrame({
        "Feature": model.feature_names_in_,
        "Importance": model.feature_importances_
    })

    importance_df = importance_df.sort_values("Importance", ascending=False)
    importance_df.to_csv(clustering_results_dir / "cluster_decision_tree_feature_importance.csv", index=False)

    # Load baseline classification results if available
    classification_results_path = results_dir / "classification" / "classification_results.csv"

    baseline_classification_results = None

    if classification_results_path.exists():
        baseline_classification_results = pd.read_csv(classification_results_path)
    else:
        print("\nClassification results not found. Skipping cluster classification comparison.")

    # Generate clustering visualizations
    print("\nGenerating clustering visualizations...")

    generate_clustering_visualizations(clustering_results, baseline_classification_results, clustering_visualizations_dir)

    print("\nClustering experiments completed successfully.")

    return clustering_results

def execute_neural_networks(train_df: pd.DataFrame, test_df: pd.DataFrame, results_dir: Path, visualizations_dir: Path):
    """Execute neural network experiments and export results and visualizations."""

    from src.neural_network_models import run_neural_network_experiments
    from src.neural_network_visualizations import generate_neural_network_visualizations

    neural_network_results_dir = results_dir / "neural_networks"
    neural_network_visualizations_dir = visualizations_dir / "neural_networks"

    neural_network_results_dir.mkdir(parents=True, exist_ok=True)
    neural_network_visualizations_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 80)
    print("NEURAL NETWORK EXPERIMENTS")
    print("=" * 80)

    # Run neural network experiments
    neural_network_results = run_neural_network_experiments(train_df, test_df)

    # Display regression results
    print("\nNeural Network Regression Results:")
    print(neural_network_results["regression_results"].to_string(index=False))

    # Display classification results
    print("\nNeural Network Classification Results:")
    print(neural_network_results["classification_results"].to_string(index=False))

    # Display validation results
    print("\nNeural Network Validation Results:")
    print(neural_network_results["validation_results"].to_string(index=False))

    # Display training history summaries
    print("\nNeural Network Training History Summary:")

    for experiment, history in neural_network_results["training_histories"].items():
        print(f"\n{experiment}:")
        print("Completed epochs:", len(history["loss"]))
        print(f"Initial training loss: {history['loss'][0]:.6f}")
        print(f"Final training loss: {history['loss'][-1]:.6f}")
        print(f"Initial validation loss: {history['val_loss'][0]:.6f}")
        print(f"Lowest validation loss: {min(history['val_loss']):.6f}")

    # Display experiment summary
    print("\nNeural Network Experiment Summary:")
    print("Regression experiments:", len(neural_network_results["regression_results"]))
    print("Classification experiments:", len(neural_network_results["classification_results"]))
    print("Final trained models:", len(neural_network_results["trained_models"]))
    print("Prediction sets:", len(neural_network_results["predictions"]))
    print("Training histories:", len(neural_network_results["training_histories"]))

    print(f"\nTotal Neural Network Execution Time: {neural_network_results['total_time']:.2f} seconds")

    # Export neural network results
    print("\nExporting neural network results...")

    neural_network_results["regression_results"].to_csv(neural_network_results_dir / "neural_regression_results.csv", index=False)
    neural_network_results["classification_results"].to_csv(neural_network_results_dir / "neural_classification_results.csv", index=False)
    neural_network_results["validation_results"].to_csv(neural_network_results_dir / "neural_validation_results.csv", index=False)

    # Export training histories
    history_records = []

    for experiment, history in neural_network_results["training_histories"].items():
        for epoch in range(len(history["loss"])):
            record = {
                "Experiment": experiment,
                "Epoch": epoch + 1
            }

            for metric, values in history.items():
                record[metric] = values[epoch]

            history_records.append(record)

    history_df = pd.DataFrame(history_records)
    history_df.to_csv(neural_network_results_dir / "neural_training_histories.csv", index=False)

    # Export regression predictions
    regression_predictions_df = test_df[["Vehicle_ID", "Global_Time", "target_speed_3s"]].copy()

    for experiment, predictions in neural_network_results["predictions"].items():
        if experiment.startswith("neural_regression"):
            if len(predictions) != len(test_df):
                raise ValueError(f"Incorrect prediction count for {experiment}.")

            regression_predictions_df[experiment] = predictions

    regression_predictions_df.to_csv(neural_network_results_dir / "neural_regression_predictions.csv", index=False)

    # Export classification predictions
    classification_predictions_df = test_df[["Vehicle_ID", "Global_Time", "target_lane_change_3s"]].copy()

    for experiment, predictions in neural_network_results["predictions"].items():
        if experiment.startswith("neural_classification"):
            if len(predictions) != len(test_df):
                raise ValueError(f"Incorrect prediction count for {experiment}.")

            classification_predictions_df[experiment] = predictions

    classification_predictions_df.to_csv(neural_network_results_dir / "neural_classification_predictions.csv", index=False)

    # Export classification scores
    classification_scores_df = test_df[["Vehicle_ID", "Global_Time", "target_lane_change_3s"]].copy()

    for experiment, scores in neural_network_results["classification_probabilities"].items():
        if len(scores) != len(test_df):
            raise ValueError(f"Incorrect classification score count for {experiment}.")

        classification_scores_df[experiment] = scores

    classification_scores_df.to_csv(neural_network_results_dir / "neural_classification_scores.csv", index=False)

    # Export execution summary
    execution_summary = pd.DataFrame([{
        "Regression Experiments": len(neural_network_results["regression_results"]),
        "Classification Experiments": len(neural_network_results["classification_results"]),
        "Final Trained Models": len(neural_network_results["trained_models"]),
        "Training Histories": len(neural_network_results["training_histories"]),
        "Total Execution Time": neural_network_results["total_time"]
    }])

    execution_summary.to_csv(neural_network_results_dir / "neural_execution_summary.csv", index=False)

    # Generate neural network visualizations
    print("\nGenerating neural network visualizations...")

    generate_neural_network_visualizations(neural_network_results, test_df, neural_network_visualizations_dir)

    print("\nNeural network experiments completed successfully.")

    return neural_network_results

def execute_comparative_evaluation(results_dir: Path, visualizations_dir: Path):
    """Execute comparative evaluation using saved experimental results."""

    comparative_results_dir = results_dir / "comparative"
    comparative_visualizations_dir = visualizations_dir / "comparative"

    comparative_results_dir.mkdir(parents=True, exist_ok=True)
    comparative_visualizations_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 80)
    print("COMPREHENSIVE COMPARATIVE EVALUATION")
    print("=" * 80)

    # Run comparative evaluation
    comparative_results = run_comparative_evaluation(results_dir)

    # Display comparative results
    for name, results_df in comparative_results.items():
        print("\n" + name.upper().replace("_", " ") + ":")
        print(results_df.to_string(index=False))

    # Export comparative results
    print("\nExporting comparative results...")
    export_comparative_results(comparative_results, comparative_results_dir)

    # Generate comparative visualizations
    print("\nGenerating comparative visualizations...")
    generate_comparative_visualizations(comparative_results, comparative_visualizations_dir)

    print("\nComparative evaluation completed successfully.")

    return comparative_results