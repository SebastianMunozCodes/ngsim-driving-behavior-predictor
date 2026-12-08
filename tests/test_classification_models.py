import unittest
import pandas as pd
import numpy as np

from src.dataset_preparation import(
    FEATURES_WITH_TRAFFIC, 
    CATEGORICAL_FEATURES, 
    BINARY_FEATURES, 
    prepare_dataset, 
    split_dataset
)
from src.classification_models import(
    evaluate_classification, 
    evaluate_majority_baseline, 
    train_logistic_regression, 
    train_decision_tree, 
    tune_classification, 
    run_classification_experiments, 
    LOGISTIC_C_VALUES, 
    TREE_MAX_DEPTHS
)


class TestClassificationModels(unittest.TestCase):

    def setUp(self):
        n = 100

        self.df = pd.DataFrame({
            "Vehicle_ID": np.repeat(np.arange(1, 11), 10)
        })

        for feature in FEATURES_WITH_TRAFFIC:
            if feature in CATEGORICAL_FEATURES:
                self.df[feature] = np.tile([1, 2], 50)
            elif feature in BINARY_FEATURES:
                self.df[feature] = 1
            else:
                self.df[feature] = np.arange(n, dtype=float)

        self.df["target_speed_3s"] = self.df["v_Vel"] + 5

        self.df["target_lane_change_3s"] = np.tile([0, 0, 0, 0, 1], 20)

        self.df["lateral_displacement_3s"] = np.tile([0.1, 0.2, 0.3, 0.4, 3.0], 20)

        self.train_df, self.test_df = split_dataset(self.df)

        self.data = prepare_dataset(self.train_df, self.test_df, include_traffic=True)

    def test_evaluate_classification_perfect_predictions(self):
        y_true = [0, 0, 1, 1]
        y_pred = [0, 0, 1, 1]

        results = evaluate_classification(y_true, y_pred)

        self.assertEqual(results["Accuracy"], 1.0)
        self.assertEqual(results["Precision"], 1.0)
        self.assertEqual(results["Recall"], 1.0)
        self.assertEqual(results["F1"], 1.0)

    def test_evaluate_classification_imperfect_predictions(self):
        y_true = [0, 0, 1, 1]
        y_pred = [0, 1, 0, 1]

        results = evaluate_classification(y_true, y_pred)

        self.assertEqual(results["Accuracy"], 0.5)
        self.assertEqual(results["Precision"], 0.5)
        self.assertEqual(results["Recall"], 0.5)
        self.assertEqual(results["F1"], 0.5)

    def test_evaluate_classification_zero_division(self):
        y_true = [0, 0, 1, 1]
        y_pred = [0, 0, 0, 0]

        results = evaluate_classification(y_true, y_pred)

        self.assertEqual(results["Accuracy"], 0.5)
        self.assertEqual(results["Precision"], 0.0)
        self.assertEqual(results["Recall"], 0.0)
        self.assertEqual(results["F1"], 0.0)

    def test_majority_baseline(self):
        y_pred, results = evaluate_majority_baseline(self.train_df, self.test_df)

        self.assertEqual(len(y_pred), len(self.test_df))
        self.assertTrue(np.all(y_pred == 0))
        self.assertAlmostEqual(results["Accuracy"], 0.8)
        self.assertEqual(results["F1"], 0.0)

    def test_logistic_regression(self):
        model, y_pred, results = train_logistic_regression(self.data, C=1.0)

        self.assertEqual(len(y_pred), len(self.test_df))
        self.assertTrue(np.isin(y_pred, [0, 1]).all())
        self.assertEqual(model.C, 1.0)
        self.assertEqual(model.class_weight, "balanced")
        self.assertGreater(results["F1"], 0.0)

    def test_decision_tree(self):
        model, y_pred, results = train_decision_tree(self.data, max_depth=5)

        self.assertEqual(len(y_pred), len(self.test_df))
        self.assertTrue(np.isin(y_pred, [0, 1]).all())
        self.assertEqual(model.max_depth, 5)
        self.assertEqual(model.criterion, "gini")
        self.assertEqual(model.class_weight, "balanced")
        self.assertGreater(results["F1"], 0.0)
        self.assertAlmostEqual(model.feature_importances_.sum(), 1.0)

    def test_logistic_hyperparameter_tuning(self):
        best_C, average_scores = tune_classification(self.train_df, model_type="logistic", include_traffic=True)

        self.assertIn(best_C, LOGISTIC_C_VALUES)
        self.assertEqual(set(average_scores.keys()), set(LOGISTIC_C_VALUES))
        self.assertEqual(average_scores[best_C], max(average_scores.values()))

        for score in average_scores.values():
            self.assertGreaterEqual(score, 0.0)
            self.assertLessEqual(score, 1.0)

    def test_tree_hyperparameter_tuning(self):
        best_depth, average_scores = tune_classification(self.train_df, model_type="tree", include_traffic=True)

        self.assertIn(best_depth, TREE_MAX_DEPTHS)
        self.assertEqual(set(average_scores.keys()), set(TREE_MAX_DEPTHS))
        self.assertEqual(average_scores[best_depth], max(average_scores.values()))

        for score in average_scores.values():
            self.assertGreaterEqual(score, 0.0)
            self.assertLessEqual(score, 1.0)

    def test_invalid_model_type(self):
        with self.assertRaises(ValueError):
            tune_classification(self.train_df, model_type="invalid")

    def test_run_classification_experiments(self):
        results_df, trained_models, predictions, tuning_results = run_classification_experiments(self.train_df, self.test_df)

        self.assertEqual(results_df.shape, (5, 8))
        self.assertEqual(len(trained_models), 4)
        self.assertEqual(len(predictions), 5)
        self.assertEqual(len(tuning_results), 4)

        for y_pred in predictions.values():
            self.assertEqual(len(y_pred), len(self.test_df))
            self.assertTrue(np.isin(y_pred, [0, 1]).all())

        for metric in ["Accuracy", "Precision", "Recall", "F1"]:
            self.assertTrue(results_df[metric].between(0, 1).all())

if __name__ == "__main__":
    unittest.main()