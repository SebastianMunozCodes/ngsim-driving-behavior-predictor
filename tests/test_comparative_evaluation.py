import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.comparative_evaluation import (
    load_experimental_results,
    compare_regression_models,
    compare_classification_models,
    analyze_regression_traffic_ablation,
    analyze_classification_traffic_ablation,
    analyze_cluster_feature_ablation,
    summarize_clustering_comparison,
    run_comparative_evaluation,
    export_comparative_results
)


class TestComparativeEvaluation(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.results_dir = Path(__file__).resolve().parents[1] / "results"
        cls.experimental_results = load_experimental_results(cls.results_dir)
        cls.comparative_results = run_comparative_evaluation(cls.results_dir)

    def test_load_experimental_results(self):
        self.assertEqual(len(self.experimental_results), 6)

        for df in self.experimental_results.values():
            self.assertIsInstance(df, pd.DataFrame)
            self.assertFalse(df.empty)

    def test_regression_comparison_dimensions(self):
        comparison = compare_regression_models(self.experimental_results)

        self.assertEqual(comparison.shape, (9, 6))
        self.assertFalse(comparison.isna().any().any())

    def test_regression_ranking(self):
        comparison = self.comparative_results["regression_comparison"]

        self.assertTrue(comparison["MSE"].is_monotonic_increasing)
        self.assertEqual(comparison.iloc[0]["Rank"], 1)
        self.assertEqual(comparison.iloc[0]["MSE"], comparison["MSE"].min())

    def test_regression_baseline_reduction(self):
        comparison = self.comparative_results["regression_comparison"]

        baseline = comparison[comparison["Model"] == "Current-Speed Baseline"].iloc[0]
        best = comparison.iloc[0]

        expected = (baseline["MSE"] - best["MSE"]) / baseline["MSE"] * 100

        self.assertAlmostEqual(baseline["MSE Reduction vs Baseline (%)"], 0)
        self.assertAlmostEqual(best["MSE Reduction vs Baseline (%)"], expected)

    def test_classification_comparison_dimensions(self):
        comparison = compare_classification_models(self.experimental_results)

        self.assertEqual(comparison.shape, (9, 7))
        self.assertFalse(comparison.isna().any().any())

    def test_classification_ranking(self):
        comparison = self.comparative_results["classification_comparison"]

        self.assertTrue(comparison["F1"].is_monotonic_decreasing)
        self.assertEqual(comparison.iloc[0]["Rank"], 1)
        self.assertEqual(comparison.iloc[0]["F1"], comparison["F1"].max())

    def test_cluster_enhanced_model_labels(self):
        comparison = self.comparative_results["classification_comparison"]

        cluster_models = comparison[comparison["Model"].str.startswith("Cluster-Enhanced")]

        self.assertEqual(len(cluster_models), 2)
        self.assertTrue((cluster_models["Traffic Features"] == "With Traffic").all())

    def test_regression_traffic_ablation(self):
        comparison = self.comparative_results["regression_comparison"]
        ablation = analyze_regression_traffic_ablation(comparison)

        self.assertEqual(ablation.shape, (4, 8))

        for _, row in ablation.iterrows():
            expected = row["MSE Without Traffic"] - row["MSE With Traffic"]
            expected_percentage = expected / row["MSE Without Traffic"] * 100

            self.assertAlmostEqual(row["MSE Reduction"], expected)
            self.assertAlmostEqual(row["MSE Reduction (%)"], expected_percentage)
            self.assertAlmostEqual(row["R2 Improvement"], row["R2 With Traffic"] - row["R2 Without Traffic"])

    def test_classification_traffic_ablation(self):
        comparison = self.comparative_results["classification_comparison"]
        ablation = analyze_classification_traffic_ablation(comparison)

        self.assertEqual(ablation.shape, (3, 9))

        for _, row in ablation.iterrows():
            expected = row["F1 With Traffic"] - row["F1 Without Traffic"]
            expected_percentage = expected / row["F1 Without Traffic"] * 100

            self.assertAlmostEqual(row["F1 Improvement"], expected)
            self.assertAlmostEqual(row["F1 Improvement (%)"], expected_percentage)

    def test_cluster_feature_ablation(self):
        comparison = self.comparative_results["classification_comparison"]
        ablation = analyze_cluster_feature_ablation(comparison)

        self.assertEqual(ablation.shape, (2, 9))

        for _, row in ablation.iterrows():
            expected = row["F1 With Clusters"] - row["F1 Without Clusters"]
            expected_percentage = expected / row["F1 Without Clusters"] * 100

            self.assertAlmostEqual(row["F1 Improvement"], expected)
            self.assertAlmostEqual(row["F1 Improvement (%)"], expected_percentage)

    def test_clustering_summary(self):
        summary = summarize_clustering_comparison(self.experimental_results)
        comparison = self.experimental_results["clustering_comparison"]

        self.assertEqual(summary.shape, (2, 3))

        kmeans = summary[summary["Algorithm"] == "K-Means"].iloc[0]
        hierarchical = summary[summary["Algorithm"] == "Hierarchical"].iloc[0]

        self.assertAlmostEqual(kmeans["Silhouette Score"], comparison["K-Means Silhouette"].max())
        self.assertAlmostEqual(hierarchical["Silhouette Score"], comparison["Hierarchical Silhouette"].max())

    def test_comparative_evaluation_runner(self):
        expected_keys = {
            "regression_comparison",
            "classification_comparison",
            "regression_traffic_ablation",
            "classification_traffic_ablation",
            "cluster_feature_ablation",
            "clustering_summary"
        }

        self.assertEqual(set(self.comparative_results.keys()), expected_keys)

    def test_export_comparative_results(self):
        expected_files = {
            "overall_regression_comparison.csv": "regression_comparison",
            "overall_classification_comparison.csv": "classification_comparison",
            "regression_traffic_ablation.csv": "regression_traffic_ablation",
            "classification_traffic_ablation.csv": "classification_traffic_ablation",
            "cluster_feature_ablation.csv": "cluster_feature_ablation",
            "clustering_summary.csv": "clustering_summary"
        }

        with tempfile.TemporaryDirectory() as temporary_dir:
            output_dir = Path(temporary_dir) / "comparative"

            export_comparative_results(self.comparative_results, output_dir)

            self.assertEqual(len(list(output_dir.glob("*.csv"))), 6)

            for filename, key in expected_files.items():
                path = output_dir / filename

                self.assertTrue(path.exists())

                exported = pd.read_csv(path, keep_default_na=False)

                pd.testing.assert_frame_equal(exported, self.comparative_results[key], check_dtype=False)


if __name__ == "__main__":
    unittest.main()