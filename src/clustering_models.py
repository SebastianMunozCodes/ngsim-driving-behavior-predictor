import time
import pandas as pd
import numpy as np

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import silhouette_score

from scipy.cluster.hierarchy import linkage, cut_tree

from src.dataset_preparation import prepare_dataset, create_cross_validation_splits, CLASSIFICATION_TARGET, RANDOM_STATE
from src.classification_models import train_logistic_regression, train_decision_tree, LOGISTIC_C_VALUES, TREE_MAX_DEPTHS

CLUSTERING_FEATURES = [
    "v_Vel",
    "v_Acc",
    "speed_change_3s",
    "mean_speed_3s",
    "mean_acceleration_3s",
    "lateral_displacement_3s",
    "Space_Headway",
    "Time_Headway"
]

K_VALUES = [2, 3, 4, 5, 6, 7, 8, 9, 10]

KMEANS_N_INIT = 10
KMEANS_MAX_ITER = 300

SILHOUETTE_SAMPLE_SIZE = 5000
HIERARCHICAL_SAMPLE_SIZE = 5000

HIERARCHICAL_LINKAGE = "ward"

def prepare_clustering_data(train_df: pd.DataFrame, test_df: pd.DataFrame):
    X_train = train_df[CLUSTERING_FEATURES].copy()
    X_test = test_df[CLUSTERING_FEATURES].copy()

    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    X_train_scaled = pd.DataFrame(X_train_scaled, columns=CLUSTERING_FEATURES, index=X_train.index)
    X_test_scaled = pd.DataFrame(X_test_scaled, columns=CLUSTERING_FEATURES, index=X_test.index)

    return X_train_scaled, X_test_scaled, scaler

def train_kmeans(X_train: pd.DataFrame, n_clusters: int):
    model = KMeans(n_clusters=n_clusters, init="k-means++", n_init=KMEANS_N_INIT, max_iter=KMEANS_MAX_ITER, random_state=RANDOM_STATE)

    model.fit(X_train)

    return model

def evaluate_clustering(X: pd.DataFrame, labels, inertia: float):
    average_loss = inertia / len(X)

    sample_size = min(SILHOUETTE_SAMPLE_SIZE, len(X))

    silhouette = silhouette_score(X, labels, sample_size=sample_size, random_state=RANDOM_STATE)

    return {
        "Inertia": inertia,
        "Average Loss": average_loss,
        "Silhouette Score": silhouette
    }

def tune_kmeans(X_train: pd.DataFrame):
    tuning_records = []
    trained_models = {}

    tuning_start_time = time.perf_counter()

    for k in K_VALUES:
        start_time = time.perf_counter()

        model = train_kmeans(X_train, n_clusters=k)

        results = evaluate_clustering(X_train, model.labels_, model.inertia_)

        elapsed_time = time.perf_counter() - start_time

        tuning_records.append({
            "K": k,
            "Inertia": results["Inertia"],
            "Average Loss": results["Average Loss"],
            "Silhouette Score": results["Silhouette Score"],
            "Training Time": elapsed_time
        })

        trained_models[k] = model

        print(f"K: {k} | Inertia: {results['Inertia']:.4f} | Average Loss: {results['Average Loss']:.6f} | Silhouette: {results['Silhouette Score']:.6f} | Time: {elapsed_time:.2f}s", flush=True)

    tuning_df = pd.DataFrame(tuning_records)

    best_k = int(tuning_df.loc[tuning_df["Silhouette Score"].idxmax(), "K"])

    total_time = time.perf_counter() - tuning_start_time

    print(f"\nBest K: {best_k}")
    print(f"Total tuning time: {total_time:.2f} seconds")

    return best_k, trained_models[best_k], tuning_df

def assign_kmeans_clusters(train_df: pd.DataFrame, test_df: pd.DataFrame, X_train_scaled: pd.DataFrame, X_test_scaled: pd.DataFrame, model):
    train_df = train_df.copy()
    test_df = test_df.copy()

    train_df["Cluster"] = model.predict(X_train_scaled)
    test_df["Cluster"] = model.predict(X_test_scaled)

    return train_df, test_df

def profile_clusters(df: pd.DataFrame):
    cluster_profiles = df.groupby("Cluster")[CLUSTERING_FEATURES].mean()

    cluster_profiles["Observations"] = df.groupby("Cluster").size()

    cluster_profiles["Proportion"] = cluster_profiles["Observations"] / len(df)

    cluster_profiles["Lane Change Rate"] = df.groupby("Cluster")[CLASSIFICATION_TARGET].mean()

    cluster_profiles = cluster_profiles.reset_index()

    return cluster_profiles

def extract_cluster_centroids(model, scaler):
    centroids = scaler.inverse_transform(model.cluster_centers_)

    centroids_df = pd.DataFrame(centroids, columns=CLUSTERING_FEATURES)

    centroids_df.insert(0, "Cluster", np.arange(len(centroids_df)))

    return centroids_df

def sample_clustering_data(X_train_scaled: pd.DataFrame):
    sample_size = min(HIERARCHICAL_SAMPLE_SIZE, len(X_train_scaled))

    X_sample = X_train_scaled.sample(n=sample_size, random_state=RANDOM_STATE)

    return X_sample

def train_hierarchical_clustering(X_sample: pd.DataFrame):
    start_time = time.perf_counter()

    linkage_matrix = linkage(X_sample.to_numpy(), method=HIERARCHICAL_LINKAGE, metric="euclidean")

    elapsed_time = time.perf_counter() - start_time

    print(f"Hierarchical clustering completed in {elapsed_time:.2f} seconds.", flush=True)

    return linkage_matrix

def assign_hierarchical_clusters(linkage_matrix, n_clusters: int):
    labels = cut_tree(linkage_matrix, n_clusters=n_clusters)

    return labels.flatten()

def tune_hierarchical_clustering(X_sample: pd.DataFrame, linkage_matrix):
    tuning_records = {}
    cluster_assignments = {}

    tuning_start_time = time.perf_counter()

    for k in K_VALUES:
        start_time = time.perf_counter()

        labels = assign_hierarchical_clusters(linkage_matrix, n_clusters=k)

        silhouette = silhouette_score(X_sample, labels)

        elapsed_time = time.perf_counter() - start_time

        tuning_records[k] = {
            "K": k,
            "Silhouette Score": silhouette,
            "Evaluation Time": elapsed_time
        }

        cluster_assignments[k] = labels

        print(f"K: {k} | Silhouette: {silhouette:.6f} | Time: {elapsed_time:.2f}s", flush=True)

    tuning_df = pd.DataFrame(list(tuning_records.values()))

    best_k = int(tuning_df.loc[tuning_df["Silhouette Score"].idxmax(), "K"])

    total_time = time.perf_counter() - tuning_start_time

    print(f"\nBest Hierarchical K: {best_k}")
    print(f"Total hierarchical evaluation time: {total_time:.2f} seconds")

    return best_k, cluster_assignments[best_k], tuning_df

def profile_hierarchical_clusters(train_df: pd.DataFrame, X_sample: pd.DataFrame, labels):
    sampled_df = train_df.loc[X_sample.index].copy()

    sampled_df["Cluster"] = labels

    cluster_profiles = profile_clusters(sampled_df)

    return sampled_df, cluster_profiles

def compare_clustering_algorithms(X_sample: pd.DataFrame, hierarchical_tuning_results: pd.DataFrame):
    comparison_records = []

    comparison_start_time = time.perf_counter()

    for k in K_VALUES:
        start_time = time.perf_counter()

        model = train_kmeans(X_sample, n_clusters=k)

        kmeans_silhouette = silhouette_score(X_sample, model.labels_)

        hierarchical_silhouette = hierarchical_tuning_results.loc[hierarchical_tuning_results["K"] == k, "Silhouette Score"].iloc[0]

        elapsed_time = time.perf_counter() - start_time

        comparison_records.append({
            "K": k,
            "K-Means Silhouette": kmeans_silhouette,
            "Hierarchical Silhouette": hierarchical_silhouette,
            "K-Means Inertia": model.inertia_,
            "K-Means Average Loss": model.inertia_ / len(X_sample),
            "K-Means Execution Time": elapsed_time
        })

        print(f"K: {k} | K-Means: {kmeans_silhouette:.6f} | Hierarchical: {hierarchical_silhouette:.6f} | Time: {elapsed_time:.2f}s", flush=True)

    comparison_df = pd.DataFrame(comparison_records)

    total_time = time.perf_counter() - comparison_start_time

    print(f"\nTotal comparison time: {total_time:.2f} seconds")

    return comparison_df

def encode_cluster_features(train_labels, test_labels, train_index, test_index):
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)

    train_labels = np.asarray(train_labels).reshape(-1, 1)
    test_labels = np.asarray(test_labels).reshape(-1, 1)

    train_encoded = encoder.fit_transform(train_labels)
    test_encoded = encoder.transform(test_labels)

    columns = encoder.get_feature_names_out(["Cluster"])

    train_encoded_df = pd.DataFrame(train_encoded, columns=columns, index=train_index)
    test_encoded_df = pd.DataFrame(test_encoded, columns=columns, index=test_index)

    return train_encoded_df, test_encoded_df

def prepare_cluster_enhanced_dataset(train_df: pd.DataFrame, test_df: pd.DataFrame, clustering_model, clustering_scaler):
    data = prepare_dataset(train_df, test_df, include_traffic=True)

    X_train_scaled = clustering_scaler.transform(train_df[CLUSTERING_FEATURES])
    X_test_scaled = clustering_scaler.transform(test_df[CLUSTERING_FEATURES])

    X_train_scaled = pd.DataFrame(X_train_scaled, columns=CLUSTERING_FEATURES, index=train_df.index)
    X_test_scaled = pd.DataFrame(X_test_scaled, columns=CLUSTERING_FEATURES, index=test_df.index)

    train_labels = clustering_model.predict(X_train_scaled)
    test_labels = clustering_model.predict(X_test_scaled)

    train_clusters, test_clusters = encode_cluster_features(train_labels, test_labels, train_df.index, test_df.index)

    data["X_train"] = pd.concat([data["X_train"], train_clusters], axis=1)
    data["X_test"] = pd.concat([data["X_test"], test_clusters], axis=1)

    return data

def tune_cluster_enhanced_classification(train_df: pd.DataFrame):
    cv_splits = create_cross_validation_splits(train_df)

    logistic_scores = {}
    tree_scores = {}

    for C in LOGISTIC_C_VALUES:
        logistic_scores[C] = []

    for depth in TREE_MAX_DEPTHS:
        tree_scores[depth] = []

    selected_clusters = []

    tuning_start_time = time.perf_counter()

    for i, (train_indices, validation_indices) in enumerate(cv_splits):
        print(f"\nCluster-Enhanced Fold {i + 1}/{len(cv_splits)}", flush=True)

        fold_train_df = train_df.iloc[train_indices]
        fold_validation_df = train_df.iloc[validation_indices]

        X_train_scaled, _X_validation_scaled, scaler = prepare_clustering_data(fold_train_df, fold_validation_df)

        best_k, clustering_model, _tuning_df = tune_kmeans(X_train_scaled)

        selected_clusters.append(best_k)

        fold_data = prepare_cluster_enhanced_dataset(fold_train_df, fold_validation_df, clustering_model, scaler)

        print("\nTuning Logistic Regression...", flush=True)

        for C in LOGISTIC_C_VALUES:
            start_time = time.perf_counter()

            _model, _y_pred, results = train_logistic_regression(fold_data, C)

            logistic_scores[C].append(results["F1"])

            elapsed_time = time.perf_counter() - start_time

            print(f"C: {C} | F1: {results['F1']:.6f} | Time: {elapsed_time:.2f}s", flush=True)

        print("\nTuning Decision Tree...", flush=True)

        for depth in TREE_MAX_DEPTHS:
            start_time = time.perf_counter()

            _model, _y_pred, results = train_decision_tree(fold_data, depth)

            tree_scores[depth].append(results["F1"])

            elapsed_time = time.perf_counter() - start_time

            print(f"Depth: {depth} | F1: {results['F1']:.6f} | Time: {elapsed_time:.2f}s", flush=True)

    logistic_average_scores = {}

    for C in LOGISTIC_C_VALUES:
        logistic_average_scores[C] = np.mean(logistic_scores[C])

    tree_average_scores = {}

    for depth in TREE_MAX_DEPTHS:
        tree_average_scores[depth] = np.mean(tree_scores[depth])

    best_C = max(logistic_average_scores, key=logistic_average_scores.get)
    best_depth = max(tree_average_scores, key=tree_average_scores.get)

    total_time = time.perf_counter() - tuning_start_time

    print(f"\nBest Logistic Regression C: {best_C}")
    print(f"Best Decision Tree Depth: {best_depth}")
    print(f"Selected Cluster Counts: {selected_clusters}")
    print(f"Total cluster-enhanced tuning time: {total_time:.2f} seconds")

    return best_C, best_depth, logistic_average_scores, tree_average_scores, selected_clusters

def run_cluster_enhanced_classification(train_df: pd.DataFrame, test_df: pd.DataFrame, clustering_model, clustering_scaler):
    experiment_results = []
    trained_models = {}
    predictions = {}
    tuning_results = {}

    # Tune classification hyperparameters
    best_C, best_depth, logistic_scores, tree_scores, selected_clusters = tune_cluster_enhanced_classification(train_df)

    tuning_results["logistic_With Clusters"] = logistic_scores
    tuning_results["tree_With Clusters"] = tree_scores

    # Prepare final cluster-enhanced dataset
    data = prepare_cluster_enhanced_dataset(train_df, test_df, clustering_model, clustering_scaler)

    print("\nCluster-Enhanced Dataset:")
    print("X_train shape:", data["X_train"].shape)
    print("X_test shape:", data["X_test"].shape)

    # Train Logistic Regression
    print("\nTraining Cluster-Enhanced Logistic Regression...", flush=True)

    model, y_pred, results = train_logistic_regression(data, best_C)

    experiment_results.append({
        "Model": "Logistic Regression",
        "Traffic Features": "With Traffic",
        "Cluster Features": "With Clusters",
        "Hyperparameter": "C",
        "Value": best_C,
        "K": clustering_model.n_clusters,
        "Accuracy": results["Accuracy"],
        "Precision": results["Precision"],
        "Recall": results["Recall"],
        "F1": results["F1"]
    })

    trained_models["logistic_With Clusters"] = model
    predictions["logistic_With Clusters"] = y_pred

    # Train Decision Tree
    print("\nTraining Cluster-Enhanced Decision Tree...", flush=True)

    model, y_pred, results = train_decision_tree(data, best_depth)

    experiment_results.append({
        "Model": "Decision Tree",
        "Traffic Features": "With Traffic",
        "Cluster Features": "With Clusters",
        "Hyperparameter": "max_depth",
        "Value": best_depth,
        "K": clustering_model.n_clusters,
        "Accuracy": results["Accuracy"],
        "Precision": results["Precision"],
        "Recall": results["Recall"],
        "F1": results["F1"]
    })

    trained_models["tree_With Clusters"] = model
    predictions["tree_With Clusters"] = y_pred

    results_df = pd.DataFrame(experiment_results)

    return results_df, trained_models, predictions, tuning_results, selected_clusters

def run_clustering_experiments(train_df: pd.DataFrame, test_df: pd.DataFrame):
    experiment_start_time = time.perf_counter()

    # Prepare clustering data
    print("\nPreparing clustering data...", flush=True)

    X_train_scaled, X_test_scaled, scaler = prepare_clustering_data(train_df, test_df)

    print("Clustering training shape:", X_train_scaled.shape)
    print("Clustering testing shape:", X_test_scaled.shape)

    # Full-dataset K-Means tuning
    print("\nTuning K-Means...", flush=True)

    best_k, kmeans_model, kmeans_tuning_results = tune_kmeans(X_train_scaled)

    # Assign K-Means clusters
    print("\nAssigning K-Means clusters...", flush=True)

    kmeans_train_df, kmeans_test_df = assign_kmeans_clusters(train_df, test_df, X_train_scaled, X_test_scaled, kmeans_model)

    # Profile K-Means clusters
    kmeans_train_profiles = profile_clusters(kmeans_train_df)
    kmeans_test_profiles = profile_clusters(kmeans_test_df)

    kmeans_centroids = extract_cluster_centroids(kmeans_model, scaler)

    # Evaluate held-out K-Means cluster quality
    test_inertia = -kmeans_model.score(X_test_scaled)

    kmeans_test_metrics = evaluate_clustering(X_test_scaled, kmeans_test_df["Cluster"].to_numpy(), test_inertia)

    # Sample training observations
    print("\nSampling data for hierarchical clustering...", flush=True)

    X_sample = sample_clustering_data(X_train_scaled)

    print("Hierarchical sample shape:", X_sample.shape)

    # Construct hierarchical tree
    print("\nTraining hierarchical clustering...", flush=True)

    linkage_matrix = train_hierarchical_clustering(X_sample)

    # Tune hierarchical cluster count
    print("\nEvaluating hierarchical clustering...", flush=True)

    best_hierarchical_k, hierarchical_labels, hierarchical_tuning_results = tune_hierarchical_clustering(X_sample, linkage_matrix)

    # Profile hierarchical clusters
    hierarchical_df, hierarchical_profiles = profile_hierarchical_clusters(train_df, X_sample, hierarchical_labels)

    # Compare clustering algorithms
    print("\nComparing K-Means and hierarchical clustering...", flush=True)

    comparison_results = compare_clustering_algorithms(X_sample, hierarchical_tuning_results)

    # Run cluster-enhanced classification
    print("\nRunning cluster-enhanced classification...", flush=True)

    classification_results, classification_models, classification_predictions, classification_tuning_results, selected_clusters = run_cluster_enhanced_classification(train_df, test_df, kmeans_model, scaler)

    total_time = time.perf_counter() - experiment_start_time

    print(f"\nTotal clustering experiment time: {total_time:.2f} seconds")

    return {
        "best_k": best_k,
        "kmeans_model": kmeans_model,
        "clustering_scaler": scaler,
        "kmeans_tuning_results": kmeans_tuning_results,
        "kmeans_train_df": kmeans_train_df,
        "kmeans_test_df": kmeans_test_df,
        "kmeans_train_profiles": kmeans_train_profiles,
        "kmeans_test_profiles": kmeans_test_profiles,
        "kmeans_centroids": kmeans_centroids,
        "kmeans_test_metrics": kmeans_test_metrics,
        "hierarchical_sample": X_sample,
        "linkage_matrix": linkage_matrix,
        "best_hierarchical_k": best_hierarchical_k,
        "hierarchical_tuning_results": hierarchical_tuning_results,
        "hierarchical_df": hierarchical_df,
        "hierarchical_profiles": hierarchical_profiles,
        "comparison_results": comparison_results,
        "classification_results": classification_results,
        "classification_models": classification_models,
        "classification_predictions": classification_predictions,
        "classification_tuning_results": classification_tuning_results,
        "selected_clusters": selected_clusters,
        "total_time": total_time
    }
