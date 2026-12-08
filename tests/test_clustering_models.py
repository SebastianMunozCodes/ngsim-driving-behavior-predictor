import unittest
from unittest.mock import patch

import pandas as pd
import numpy as np

from src import clustering_models as cm
from src.dataset_preparation import (
    FEATURES_WITH_TRAFFIC, 
    CATEGORICAL_FEATURES, 
    BINARY_FEATURES, 
    REGRESSION_TARGET, 
    CLASSIFICATION_TARGET, 
    RANDOM_STATE, 
    split_dataset
)


class TestClusteringModels(unittest.TestCase):

    def setUp(self):
        rng = np.random.default_rng(RANDOM_STATE)

        n = 200

        df = pd.DataFrame({
            "Vehicle_ID": np.repeat(np.arange(1, 21), 10)
        })

        for feature in FEATURES_WITH_TRAFFIC:
            if feature in CATEGORICAL_FEATURES:
                df[feature] = np.tile([1, 2], n // 2)
            elif feature in BINARY_FEATURES:
                df[feature] = np.tile([0, 1], n // 2)
            else:
                df[feature] = rng.normal(0, 1, n)

        # Create two distinguishable driving behavior groups
        df["v_Vel"] = np.repeat([25.0, 55.0], n // 2) + rng.normal(0, 2, n)
        df["v_Acc"] = np.repeat([-1.0, 1.0], n // 2) + rng.normal(0, 0.2, n)
        df["mean_speed_3s"] = df["v_Vel"] + rng.normal(0, 1, n)
        df["mean_acceleration_3s"] = df["v_Acc"] + rng.normal(0, 0.1, n)
        df["speed_change_3s"] = df["v_Acc"] * 3
        df["Space_Headway"] = np.repeat([30.0, 100.0], n // 2)
        df["Time_Headway"] = df["Space_Headway"] / df["v_Vel"]

        df[REGRESSION_TARGET] = df["v_Vel"] + 5
        df[CLASSIFICATION_TARGET] = np.tile([0, 0, 0, 0, 1], n // 5)

        self.train_df, self.test_df = split_dataset(df)

        self.X_train, self.X_test, self.scaler = cm.prepare_clustering_data(self.train_df, self.test_df)

    def test_prepare_clustering_data(self):
        self.assertEqual(self.X_train.shape, (len(self.train_df), 8))
        self.assertEqual(self.X_test.shape, (len(self.test_df), 8))

        self.assertEqual(list(self.X_train.columns), cm.CLUSTERING_FEATURES)
        self.assertEqual(list(self.X_test.columns), cm.CLUSTERING_FEATURES)

        self.assertTrue(self.X_train.index.equals(self.train_df.index))
        self.assertTrue(self.X_test.index.equals(self.test_df.index))

        self.assertFalse(self.X_train.isna().any().any())
        self.assertFalse(self.X_test.isna().any().any())

    def test_scaler_training_only(self):
        expected_means = self.train_df[cm.CLUSTERING_FEATURES].mean().to_numpy()

        np.testing.assert_allclose(self.scaler.mean_, expected_means)
        np.testing.assert_allclose(self.X_train.mean().to_numpy(), np.zeros(8), atol=1e-10)

        expected_test = self.scaler.transform(self.test_df[cm.CLUSTERING_FEATURES])

        np.testing.assert_allclose(self.X_test.to_numpy(), expected_test)

    def test_train_kmeans(self):
        model = cm.train_kmeans(self.X_train, n_clusters=2)

        self.assertEqual(model.n_clusters, 2)
        self.assertEqual(model.cluster_centers_.shape, (2, 8))
        self.assertEqual(len(model.labels_), len(self.X_train))
        self.assertEqual(len(np.unique(model.labels_)), 2)
        self.assertGreaterEqual(model.inertia_, 0)

    def test_evaluate_clustering(self):
        model = cm.train_kmeans(self.X_train, n_clusters=2)

        results = cm.evaluate_clustering(self.X_train, model.labels_, model.inertia_)

        self.assertIn("Inertia", results)
        self.assertIn("Average Loss", results)
        self.assertIn("Silhouette Score", results)

        self.assertAlmostEqual(results["Inertia"], model.inertia_)
        self.assertAlmostEqual(results["Average Loss"], model.inertia_ / len(self.X_train))

        self.assertGreaterEqual(results["Silhouette Score"], -1)
        self.assertLessEqual(results["Silhouette Score"], 1)

    def test_tune_kmeans(self):
        with patch.object(cm, "K_VALUES", [2, 3]):
            best_k, model, tuning_df = cm.tune_kmeans(self.X_train)

        self.assertEqual(len(tuning_df), 2)
        self.assertIn(best_k, [2, 3])
        self.assertEqual(model.n_clusters, best_k)

        expected_k = tuning_df.loc[tuning_df["Silhouette Score"].idxmax(), "K"]

        self.assertEqual(best_k, expected_k)

    def test_assign_kmeans_clusters(self):
        model = cm.train_kmeans(self.X_train, n_clusters=2)

        train_clustered, test_clustered = cm.assign_kmeans_clusters(self.train_df, self.test_df, self.X_train, self.X_test, model)

        self.assertIn("Cluster", train_clustered.columns)
        self.assertIn("Cluster", test_clustered.columns)

        self.assertEqual(len(train_clustered), len(self.train_df))
        self.assertEqual(len(test_clustered), len(self.test_df))

        np.testing.assert_array_equal(train_clustered["Cluster"], model.predict(self.X_train))
        np.testing.assert_array_equal(test_clustered["Cluster"], model.predict(self.X_test))

        self.assertNotIn("Cluster", self.train_df.columns)
        self.assertNotIn("Cluster", self.test_df.columns)

    def test_profile_clusters(self):
        df = self.train_df.copy()

        df["Cluster"] = np.arange(len(df)) % 2

        profiles = cm.profile_clusters(df)

        self.assertEqual(len(profiles), 2)
        self.assertEqual(profiles["Observations"].sum(), len(df))
        self.assertAlmostEqual(profiles["Proportion"].sum(), 1.0)

        for _, row in profiles.iterrows():
            cluster_df = df[df["Cluster"] == row["Cluster"]]

            self.assertAlmostEqual(row["v_Vel"], cluster_df["v_Vel"].mean())
            self.assertAlmostEqual(row["Lane Change Rate"], cluster_df[CLASSIFICATION_TARGET].mean())

    def test_extract_cluster_centroids(self):
        model = cm.train_kmeans(self.X_train, n_clusters=2)

        centroids = cm.extract_cluster_centroids(model, self.scaler)

        self.assertEqual(centroids.shape, (2, 9))
        self.assertEqual(list(centroids.columns), ["Cluster"] + cm.CLUSTERING_FEATURES)

        expected_centroids = self.scaler.inverse_transform(model.cluster_centers_)

        np.testing.assert_allclose(centroids[cm.CLUSTERING_FEATURES].to_numpy(), expected_centroids)

    def test_sample_clustering_data(self):
        with patch.object(cm, "HIERARCHICAL_SAMPLE_SIZE", 50):
            sample1 = cm.sample_clustering_data(self.X_train)
            sample2 = cm.sample_clustering_data(self.X_train)

        self.assertEqual(sample1.shape, (50, 8))
        self.assertTrue(sample1.index.is_unique)
        self.assertTrue(sample1.index.isin(self.X_train.index).all())

        pd.testing.assert_frame_equal(sample1, sample2)

    def test_train_hierarchical_clustering(self):
        sample = self.X_train.iloc[:50]

        linkage_matrix = cm.train_hierarchical_clustering(sample)

        self.assertEqual(linkage_matrix.shape, (49, 4))
        self.assertEqual(linkage_matrix[-1, 3], 50)

        self.assertTrue(np.isfinite(linkage_matrix).all())
        self.assertTrue((linkage_matrix[:, 2] >= 0).all())

    def test_assign_hierarchical_clusters(self):
        sample = self.X_train.iloc[:50]

        linkage_matrix = cm.train_hierarchical_clustering(sample)

        labels = cm.assign_hierarchical_clusters(linkage_matrix, n_clusters=3)

        self.assertEqual(labels.shape, (50,))
        self.assertEqual(len(np.unique(labels)), 3)

    def test_tune_hierarchical_clustering(self):
        sample = self.X_train.iloc[:50]

        linkage_matrix = cm.train_hierarchical_clustering(sample)

        with patch.object(cm, "K_VALUES", [2, 3]):
            best_k, labels, tuning_df = cm.tune_hierarchical_clustering(sample, linkage_matrix)

        self.assertEqual(len(tuning_df), 2)
        self.assertEqual(len(labels), 50)
        self.assertEqual(len(np.unique(labels)), best_k)

        expected_k = tuning_df.loc[tuning_df["Silhouette Score"].idxmax(), "K"]

        self.assertEqual(best_k, expected_k)

    def test_profile_hierarchical_clusters(self):
        sample = self.X_train.iloc[:50]

        linkage_matrix = cm.train_hierarchical_clustering(sample)
        labels = cm.assign_hierarchical_clusters(linkage_matrix, n_clusters=2)

        sampled_df, profiles = cm.profile_hierarchical_clusters(self.train_df, sample, labels)

        self.assertEqual(len(sampled_df), 50)
        self.assertEqual(len(profiles), 2)
        self.assertEqual(profiles["Observations"].sum(), 50)
        self.assertAlmostEqual(profiles["Proportion"].sum(), 1.0)

        self.assertTrue(sampled_df.index.equals(sample.index))

        np.testing.assert_array_equal(sampled_df["Cluster"], labels)

    def test_compare_clustering_algorithms(self):
        sample = self.X_train.iloc[:50]

        linkage_matrix = cm.train_hierarchical_clustering(sample)

        with patch.object(cm, "K_VALUES", [2, 3]):
            _best_k, _labels, hierarchical_results = cm.tune_hierarchical_clustering(sample, linkage_matrix)

            comparison = cm.compare_clustering_algorithms(sample, hierarchical_results)

        self.assertEqual(comparison.shape, (2, 6))
        self.assertEqual(comparison["K"].tolist(), [2, 3])

        np.testing.assert_allclose(comparison["Hierarchical Silhouette"], hierarchical_results["Silhouette Score"])

        self.assertTrue(comparison["K-Means Silhouette"].between(-1, 1).all())

    def test_encode_cluster_features(self):
        train_labels = np.array([0, 1, 0, 1])
        test_labels = np.array([1, 0])

        train_index = pd.Index([10, 11, 12, 13])
        test_index = pd.Index([20, 21])

        train_encoded, test_encoded = cm.encode_cluster_features(train_labels, test_labels, train_index, test_index)

        self.assertEqual(train_encoded.shape, (4, 2))
        self.assertEqual(test_encoded.shape, (2, 2))

        self.assertEqual(list(train_encoded.columns), ["Cluster_0", "Cluster_1"])
        self.assertTrue(train_encoded.index.equals(train_index))
        self.assertTrue(test_encoded.index.equals(test_index))

        np.testing.assert_array_equal(train_encoded.to_numpy(), [[1, 0], [0, 1], [1, 0], [0, 1]])
        np.testing.assert_array_equal(test_encoded.to_numpy(), [[0, 1], [1, 0]])

    def test_prepare_cluster_enhanced_dataset(self):
        model = cm.train_kmeans(self.X_train, n_clusters=2)

        data = cm.prepare_cluster_enhanced_dataset(self.train_df, self.test_df, model, self.scaler)

        self.assertIn("Cluster_0", data["X_train"].columns)
        self.assertIn("Cluster_1", data["X_train"].columns)

        self.assertEqual(len(data["X_train"]), len(self.train_df))
        self.assertEqual(len(data["X_test"]), len(self.test_df))

        self.assertTrue(data["X_train"].columns.equals(data["X_test"].columns))
        self.assertTrue(data["X_train"].index.equals(data["y_train_clf"].index))
        self.assertTrue(data["X_test"].index.equals(data["y_test_clf"].index))

        self.assertFalse(data["X_train"].isna().any().any())
        self.assertFalse(data["X_test"].isna().any().any())

        self.assertTrue((data["X_train"][["Cluster_0", "Cluster_1"]].sum(axis=1) == 1).all())
        self.assertTrue((data["X_test"][["Cluster_0", "Cluster_1"]].sum(axis=1) == 1).all())

    def test_tune_cluster_enhanced_classification(self):
        with patch.object(cm, "K_VALUES", [2, 3]), patch.object(cm, "LOGISTIC_C_VALUES", [0.1, 1.0]), patch.object(cm, "TREE_MAX_DEPTHS", [3, 5]), patch.object(cm, "KMEANS_N_INIT", 2):
            best_C, best_depth, logistic_scores, tree_scores, selected_clusters = cm.tune_cluster_enhanced_classification(self.train_df)

        self.assertEqual(best_C, max(logistic_scores, key=logistic_scores.get))
        self.assertEqual(best_depth, max(tree_scores, key=tree_scores.get))

        self.assertEqual(len(logistic_scores), 2)
        self.assertEqual(len(tree_scores), 2)
        self.assertEqual(len(selected_clusters), 5)

        self.assertTrue(all(k in [2, 3] for k in selected_clusters))
        self.assertTrue(all(0 <= score <= 1 for score in logistic_scores.values()))
        self.assertTrue(all(0 <= score <= 1 for score in tree_scores.values()))

    def test_run_clustering_experiments(self):
        with patch.object(cm, "K_VALUES", [2, 3]), patch.object(cm, "LOGISTIC_C_VALUES", [0.1, 1.0]), patch.object(cm, "TREE_MAX_DEPTHS", [3, 5]), patch.object(cm, "KMEANS_N_INIT", 2), patch.object(cm, "HIERARCHICAL_SAMPLE_SIZE", 50):
            results = cm.run_clustering_experiments(self.train_df, self.test_df)

        self.assertIn(results["best_k"], [2, 3])
        self.assertIn(results["best_hierarchical_k"], [2, 3])

        self.assertEqual(len(results["kmeans_tuning_results"]), 2)
        self.assertEqual(len(results["hierarchical_tuning_results"]), 2)
        self.assertEqual(len(results["comparison_results"]), 2)

        self.assertEqual(len(results["kmeans_train_df"]), len(self.train_df))
        self.assertEqual(len(results["kmeans_test_df"]), len(self.test_df))

        self.assertEqual(len(results["kmeans_train_profiles"]), results["best_k"])
        self.assertEqual(len(results["kmeans_centroids"]), results["best_k"])

        self.assertEqual(results["hierarchical_sample"].shape, (50, 8))
        self.assertEqual(results["linkage_matrix"].shape, (49, 4))
        self.assertEqual(len(results["hierarchical_profiles"]), results["best_hierarchical_k"])

        self.assertEqual(len(results["classification_results"]), 2)
        self.assertEqual(len(results["classification_models"]), 2)
        self.assertEqual(len(results["classification_predictions"]), 2)
        self.assertEqual(len(results["classification_tuning_results"]), 2)
        self.assertEqual(len(results["selected_clusters"]), 5)

        for predictions in results["classification_predictions"].values():
            self.assertEqual(len(predictions), len(self.test_df))

        for metric in ["Accuracy", "Precision", "Recall", "F1"]:
            self.assertTrue(results["classification_results"][metric].between(0, 1).all())

        self.assertGreaterEqual(results["total_time"], 0)


if __name__ == "__main__":
    unittest.main()