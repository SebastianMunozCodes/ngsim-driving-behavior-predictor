from pathlib import Path
import pandas as pd
import argparse

from src.data_loader import load_data
from src.preprocessing import preprocess_data
from src.target_construction import construct_targets
from src.feature_engineering import engineer_features
from src.dataset_preparation import (
    split_dataset,
    prepare_dataset,
    create_cross_validation_splits
)
from src.regression_models import run_regression_experiments
from src.regression_visualizations import generate_regression_visualizations
from src.classification_models import run_classification_experiments
from src.classification_visualizations import generate_classification_visualizations
from src.clustering_models import run_clustering_experiments
from src.clustering_visualizations import generate_clustering_visualizations
from src.comparative_evaluation import run_comparative_evaluation
from src.comparative_evaluation import export_comparative_results
from src.comparative_visualizations import generate_comparative_visualizations

def parse_arguments():
    parser = argparse.ArgumentParser(description="NGSIM Driving Behavior Predictor")

    parser.add_argument("--regression", action="store_true", help="Run regression experiments")
    parser.add_argument("--classification", action="store_true", help="Run classification experiments")
    parser.add_argument("--clustering", action="store_true", help="Run clustering experiments")
    parser.add_argument("--neural-networks", action="store_true", help="Run neural network experiments")
    parser.add_argument("--compare", action="store_true", help="Run comparative evaluation using saved experimental results")
    parser.add_argument("--all", action="store_true", help="Run all experiments and comparative evaluation")

    return parser.parse_args()

def execute_comparative_evaluation(results_dir: Path, visualizations_dir: Path):
    print("\n" + "=" * 80)
    print("COMPREHENSIVE COMPARATIVE EVALUATION")
    print("=" * 80)

    comparative_results = run_comparative_evaluation(results_dir)

    for name, results_df in comparative_results.items():
        print("\n" + name.upper().replace("_", " ") + ":")
        print(results_df.to_string(index=False))

    print("\nExporting comparative results...")

    export_comparative_results(comparative_results, results_dir / "comparative")

    print("\nGenerating comparative visualizations...")

    generate_comparative_visualizations(comparative_results, visualizations_dir / "comparative")

    print("\nComparative evaluation completed successfully.")

def main():
    args = parse_arguments()

    project_root = Path(__file__).resolve().parent

    raw_data_path = project_root / "data" / "raw" / "ngsim_us101.csv"
    processed_data_path = (project_root / "data" / "processed" / "ngsim_us101_cleaned.csv")
    labeled_data_path = project_root / "data" / "processed" / "ngsim_us101_labeled.csv"
    visualizations_dir = project_root / "visualizations"
    results_dir = project_root / "results"
    regression_results_dir = results_dir / "regression"
    classification_results_dir = results_dir / "classification"
    clustering_results_dir = results_dir / "clustering"

    regression_visualizations_dir = visualizations_dir / "regression"
    classification_visualizations_dir = visualizations_dir / "classification"
    clustering_visualizations_dir = visualizations_dir / "clustering"

    neural_network_results_dir = results_dir / "neural_networks"
    neural_network_visualizations_dir = visualizations_dir / "neural_networks"

    # Run standalone comparative evaluation without loading the dataset
    if args.compare and not any([args.regression, args.classification, args.clustering, args.neural_networks, args.all]):
        execute_comparative_evaluation(results_dir, visualizations_dir)
        return

    # Load raw dataset
    print("Loading raw dataset...")
    df = load_data(raw_data_path)
    print(f"Raw dataset shape: {df.shape}")

    # Preprocess dataset
    print("\nPreprocessing dataset...")
    df = preprocess_data(df)
    print(f"Processed dataset shape: {df.shape}")

    # Export cleaned dataset
    df.to_csv(processed_data_path, index=False)
    print("\nData preprocessing completed successfully.")

    # Verify exported dataset
    cleaned_df = load_data(processed_data_path)

    print("\nExport Verification:")
    print("Shape:", cleaned_df.shape)
    print("Unique vehicles:", cleaned_df["Vehicle_ID"].nunique())
    print("Missing values:", cleaned_df.isna().sum().sum())
    print("Duplicate observations:",
        cleaned_df.duplicated(subset=["Vehicle_ID", "Global_Time"]).sum())

    cleaned_df.info()

    # Construct prediction targets
    print("\nConstructing prediction targets...")
    labeled_df = construct_targets(cleaned_df)

    print("Labeled dataset shape:", labeled_df.shape)
    print("Observations removed:", len(cleaned_df) - len(labeled_df))
    print("Missing values:", labeled_df.isna().sum().sum())

    # Examine regression target
    print("\nRegression Target Summary:")
    print(labeled_df["target_speed_3s"].describe())

    # Examine classification target distribution
    print("\nClassification Target Distribution:")
    print(labeled_df["target_lane_change_3s"].value_counts())

    print("\nClassification Target Proportions:")
    print(labeled_df["target_lane_change_3s"].value_counts(normalize=True))

    # Export labeled dataset
    labeled_df.to_csv(labeled_data_path, index=False)
    print("\nPrediction target construction completed successfully.")

    # Construct engineered features
    print("\nEngineering features...")
    featured_df = engineer_features(cleaned_df)

    print("Feature-engineered dataset shape:", featured_df.shape)
    print("Engineered features:", featured_df.shape[1] - cleaned_df.shape[1])

    # Combine engineered features with prediction targets
    final_df = featured_df.merge(
        labeled_df[[
            "Vehicle_ID",
            "Global_Time",
            "target_speed_3s",
            "target_lane_change_3s"
        ]],
        on=["Vehicle_ID", "Global_Time"],
        how="inner",
        validate="one_to_one"
    )

    # Verify final dataset
    print("\nFinal Dataset Verification:")
    print("Shape:", final_df.shape)
    print("Unique vehicles:", final_df["Vehicle_ID"].nunique())
    print("Observations removed:", len(cleaned_df) - len(final_df))
    print("Missing values:", final_df.isna().sum().sum())
    print("Duplicate observations:",
        final_df.duplicated(subset=["Vehicle_ID", "Global_Time"]).sum())

    print("\nFinal Classification Target Distribution:")
    print(final_df["target_lane_change_3s"].value_counts())

    print("\nFinal Classification Target Proportions:")
    print(final_df["target_lane_change_3s"].value_counts(normalize=True))

    print("\nFeature engineering completed successfully.")

    # Split dataset by vehicle
    print("\nSplitting dataset into training and testing sets...")
    train_df, test_df = split_dataset(final_df)

    print("Training observations:", len(train_df))
    print("Testing observations:", len(test_df))

    print("Training vehicles:", train_df["Vehicle_ID"].nunique())
    print("Testing vehicles:", test_df["Vehicle_ID"].nunique())

    # Verify vehicle separation
    train_vehicles = set(train_df["Vehicle_ID"])
    test_vehicles = set(test_df["Vehicle_ID"])

    overlapping_vehicles = train_vehicles.intersection(test_vehicles)

    print("Overlapping vehicles:", len(overlapping_vehicles))

    assert len(overlapping_vehicles) == 0
    assert len(train_df) + len(test_df) == len(final_df)

    # Prepare dataset with surrounding traffic features
    print("\nPreparing dataset with traffic features...")

    data_with_traffic = prepare_dataset(
        train_df,
        test_df,
        include_traffic=True
    )

    print("X_train shape:", data_with_traffic["X_train"].shape)
    print("X_test shape:", data_with_traffic["X_test"].shape)

    # Prepare dataset without surrounding traffic features
    print("\nPreparing dataset without traffic features...")

    data_without_traffic = prepare_dataset(
        train_df,
        test_df,
        include_traffic=False
    )

    print("X_train shape:", data_without_traffic["X_train"].shape)
    print("X_test shape:", data_without_traffic["X_test"].shape)

    # Verify prepared datasets
    print("\nPrepared Dataset Verification:")

    for name, data in [
        ("With traffic", data_with_traffic),
        ("Without traffic", data_without_traffic)
    ]:
        print(f"\n{name}:")

        print("Training missing values:",
              data["X_train"].isna().sum().sum())

        print("Testing missing values:",
              data["X_test"].isna().sum().sum())

        print("Regression training targets:",
              data["y_train_reg"].shape)

        print("Regression testing targets:",
              data["y_test_reg"].shape)

        print("Classification training targets:",
              data["y_train_clf"].shape)

        print("Classification testing targets:",
              data["y_test_clf"].shape)

        print("Matching feature columns:",
              data["X_train"].columns.equals(
                  data["X_test"].columns
              ))

    # Examine classification target distributions
    print("\nTraining Classification Target Proportions:")
    print(train_df["target_lane_change_3s"].value_counts(normalize=True))

    print("\nTesting Classification Target Proportions:")
    print(test_df["target_lane_change_3s"].value_counts(normalize=True))

    # Establish grouped cross-validation
    print("\nCreating grouped cross-validation splits...")

    cv_splits = create_cross_validation_splits(train_df)

    for i, (train_indices, validation_indices) in enumerate(cv_splits):
        fold_train = train_df.iloc[train_indices]
        fold_validation = train_df.iloc[validation_indices]

        fold_train_vehicles = set(fold_train["Vehicle_ID"])
        fold_validation_vehicles = set(fold_validation["Vehicle_ID"])

        overlap = fold_train_vehicles.intersection(
            fold_validation_vehicles
        )

        print(f"\nFold {i + 1}:")
        print("Training observations:", len(fold_train))
        print("Validation observations:", len(fold_validation))
        print("Training vehicles:", len(fold_train_vehicles))
        print("Validation vehicles:", len(fold_validation_vehicles))
        print("Overlapping vehicles:", len(overlap))
        print("Validation positive targets:",
              fold_validation["target_lane_change_3s"].sum())

        assert len(overlap) == 0

    print("\nDataset preparation completed successfully.")

    if args.regression or args.all:
        # Run regression experiments
        print("\nRunning regression experiments...")

        regression_results, regression_models, regression_predictions, regression_tuning_results = (
            run_regression_experiments(train_df, test_df)
        )

        # Display regression results
        print("\nRegression Experiment Results:")
        print(regression_results.to_string(index=False))

        # Display hyperparameter tuning results
        print("\nRegression Hyperparameter Tuning Results:")

        for experiment, scores in regression_tuning_results.items():
            print(f"\n{experiment}:")

            for alpha, mse in scores.items():
                print(f"Alpha: {alpha}, Mean Validation MSE: {mse:.6f}")

        # Verify regression results
        print("\nRegression Experiment Verification:")

        print("Completed experiments:", len(regression_results))
        print("Trained regression models:", len(regression_models))
        print("Prediction sets:", len(regression_predictions))
        print("Hyperparameter tuning experiments:",
            len(regression_tuning_results))

        assert len(regression_results) == 7
        assert len(regression_models) == 6
        assert len(regression_predictions) == 7
        assert len(regression_tuning_results) == 4

        # Verify prediction dimensions
        for name, predictions in regression_predictions.items():
            assert len(predictions) == len(test_df)

            print(f"{name}: {len(predictions)} predictions")

        print("\nRegression experiments completed successfully.")    
        
        # Generate regression visualizations
        print("\nGenerating regression visualizations...")

        generate_regression_visualizations(
            regression_results, 
            regression_predictions, 
            regression_tuning_results, 
            test_df, 
            regression_visualizations_dir
        )

        # Export regression experiment results
        print("\nExporting regression results...")

        regression_results_dir.mkdir(parents=True, exist_ok=True)

        regression_results.to_csv(regression_results_dir / "regression_results.csv", index=False)

        # Export regression hyperparameter tuning results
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
            regression_predictions_df[name] = predictions

        regression_predictions_df.to_csv(regression_results_dir / "regression_predictions.csv", index=False)

        print("\nRegression results exported successfully.")

    if args.classification or args.all:
        # Run classification experiments
        print("\nRunning classification experiments...")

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

        # Verify classification results
        print("\nClassification Experiment Verification:")

        print("Completed experiments:", len(classification_results))
        print("Trained classification models:", len(classification_models))
        print("Prediction sets:", len(classification_predictions))
        print("Hyperparameter tuning experiments:", len(classification_tuning_results))

        assert len(classification_results) == 5
        assert len(classification_models) == 4
        assert len(classification_predictions) == 5
        assert len(classification_tuning_results) == 4

        # Verify prediction dimensions
        for name, predictions in classification_predictions.items():
            assert len(predictions) == len(test_df)
            print(f"{name}: {len(predictions)} predictions")

        print("\nClassification experiments completed successfully.")

        # Generate classification visualizations
        print("\nGenerating classification visualizations...")

        generate_classification_visualizations(
            classification_results, 
            classification_models, 
            classification_predictions, 
            classification_tuning_results, 
            test_df, 
            classification_visualizations_dir
        )

        # Export classification experiment results
        print("\nExporting classification results...")

        classification_results_dir.mkdir(parents=True, exist_ok=True)
        classification_results.to_csv(classification_results_dir / "classification_results.csv", index=False)

        # Export classification hyperparameter tuning results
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

        print("\nClassification results exported successfully.")

    if args.clustering or args.all:
        print("\n" + "=" * 80)
        print("UNSUPERVISED LEARNING EXPERIMENTS")
        print("=" * 80)

        clustering_results = run_clustering_experiments(train_df, test_df)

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

        print("\nHierarchical Clustering Tuning Results:")
        print(clustering_results["hierarchical_tuning_results"].to_string(index=False))

        print("\nOptimal Hierarchical Cluster Count:")
        print(clustering_results["best_hierarchical_k"])

        print("\nHierarchical Cluster Profiles:")
        print(clustering_results["hierarchical_profiles"].to_string(index=False))

        print("\nClustering Algorithm Comparison:")
        print(clustering_results["comparison_results"].to_string(index=False))

        print("\nCluster-Enhanced Classification Results:")
        print(clustering_results["classification_results"].to_string(index=False))

        print("\nCluster-Enhanced Classification Hyperparameter Tuning:")

        for experiment, scores in clustering_results["classification_tuning_results"].items():
            print(f"\n{experiment}")

            for parameter, score in scores.items():
                print(f"Parameter: {parameter} | Mean Validation F1: {score:.6f}")

        print("\nSelected Cluster Counts Across Cross-Validation Folds:")
        print(clustering_results["selected_clusters"])

        print(f"\nTotal Clustering Execution Time: {clustering_results['total_time']:.2f} seconds")

        # Generate clustering visualizations
        print("\nGenerating clustering visualizations...")

        classification_results_path = classification_results_dir / "classification_results.csv"

        if classification_results_path.exists():
            baseline_classification_results = pd.read_csv(classification_results_path)
            generate_clustering_visualizations(clustering_results, baseline_classification_results, clustering_visualizations_dir)
        else:
            print("Classification results not found. Run --classification to enable the classification comparison.")

        # Export clustering results
        print("\nExporting clustering results...")

        clustering_results_dir.mkdir(parents=True, exist_ok=True)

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

        print("\nClustering results exported successfully.")

    if args.neural_networks or args.all:
        from src.neural_network_models import run_neural_network_experiments
        from src.neural_network_visualizations import generate_neural_network_visualizations

        print("\n" + "=" * 80)
        print("NEURAL NETWORK EXPERIMENTS")
        print("=" * 80)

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

        # Display experiment verification
        print("\nNeural Network Experiment Summary:")
        print("Regression experiments:", len(neural_network_results["regression_results"]))
        print("Classification experiments:", len(neural_network_results["classification_results"]))
        print("Final trained models:", len(neural_network_results["trained_models"]))
        print("Prediction sets:", len(neural_network_results["predictions"]))
        print("Training histories:", len(neural_network_results["training_histories"]))

        print(f"\nTotal Neural Network Execution Time: {neural_network_results['total_time']:.2f} seconds")

        print("\nNeural network experiments completed successfully.")

        # Export neural network results
        print("\nExporting neural network results...")

        neural_network_results_dir.mkdir(parents=True, exist_ok=True)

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
                regression_predictions_df[experiment] = predictions

        regression_predictions_df.to_csv(neural_network_results_dir / "neural_regression_predictions.csv", index=False)

        # Export classification predictions
        classification_predictions_df = test_df[["Vehicle_ID", "Global_Time", "target_lane_change_3s"]].copy()

        for experiment, predictions in neural_network_results["predictions"].items():
            if experiment.startswith("neural_classification"):
                classification_predictions_df[experiment] = predictions

        classification_predictions_df.to_csv(neural_network_results_dir / "neural_classification_predictions.csv", index=False)

        # Export classification scores
        classification_scores_df = test_df[["Vehicle_ID", "Global_Time", "target_lane_change_3s"]].copy()

        for experiment, scores in neural_network_results["classification_probabilities"].items():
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

        print("\nNeural network results exported successfully.")

        # Generate neural network visualizations
        print("\nGenerating neural network visualizations...")

        generate_neural_network_visualizations(neural_network_results, test_df, neural_network_visualizations_dir)

        print("\nNeural network visualizations generated successfully.")

    if args.compare or args.all:
        execute_comparative_evaluation(results_dir, visualizations_dir)

        
if __name__ == "__main__":
    main()