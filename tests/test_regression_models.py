import unittest
import pandas as pd
import numpy as np

from src.dataset_preparation import (
    FEATURES_WITH_TRAFFIC,
    REGRESSION_TARGET,
    CLASSIFICATION_TARGET,
    split_dataset,
    prepare_dataset
)

from src.regression_models import (
    RIDGE_ALPHAS,
    LASSO_ALPHAS,
    evaluate_regression,
    evaluate_speed_baseline,
    train_linear_regression,
    train_ridge_regression,
    train_lasso_regression,
    tune_regularization,
    run_regression_experiments
)


def create_test_dataset():
    num_observations = 100

    df = pd.DataFrame()

    for feature in FEATURES_WITH_TRAFFIC:
        df[feature] = np.arange(num_observations, dtype=float)

    df["Vehicle_ID"] = np.repeat(np.arange(1, 11), 10)
    df["Lane_ID"] = np.tile([1, 2, 3, 4, 5], 20)
    df["v_Class"] = np.tile([1, 2], 50)

    df["recent_lane_change_3s"] = 0
    df["has_preceding_vehicle"] = 1
    df["has_following_vehicle"] = 1
    df["preceding_speed_available"] = 1
    df["following_speed_available"] = 1

    df[REGRESSION_TARGET] = df["v_Vel"] + 5
    df[CLASSIFICATION_TARGET] = np.tile([0, 0, 0, 0, 1], 20)

    return df


class TestRegressionModels(unittest.TestCase):

    def setUp(self):
        self.df = create_test_dataset()
        self.train_df, self.test_df = split_dataset(self.df)
        self.data = prepare_dataset(self.train_df, self.test_df)

    def test_evaluate_regression(self):
        y_true = np.array([10, 20, 30])
        y_pred = np.array([10, 20, 30])

        results = evaluate_regression(y_true, y_pred)

        self.assertAlmostEqual(results["MSE"], 0.0)
        self.assertAlmostEqual(results["R2"], 1.0)

        y_pred = np.array([12, 22, 32])

        results = evaluate_regression(y_true, y_pred)

        self.assertAlmostEqual(results["MSE"], 4.0)
        self.assertAlmostEqual(results["R2"], 0.94)

    def test_speed_baseline(self):
        results = evaluate_speed_baseline(self.test_df)

        self.assertAlmostEqual(results["MSE"], 25.0)
        self.assertTrue(np.isfinite(results["R2"]))

    def test_linear_regression(self):
        model, y_pred, results = train_linear_regression(self.data)

        self.assertEqual(len(y_pred), len(self.test_df))
        self.assertTrue(np.isfinite(y_pred).all())

        self.assertAlmostEqual(results["MSE"], 0.0)
        self.assertAlmostEqual(results["R2"], 1.0)

        self.assertEqual(len(model.coef_), self.data["X_train"].shape[1])

    def test_ridge_regression(self):
        model, y_pred, results = train_ridge_regression(self.data, alpha=1.0)

        self.assertEqual(model.alpha, 1.0)
        self.assertEqual(len(y_pred), len(self.test_df))
        self.assertTrue(np.isfinite(y_pred).all())

        self.assertGreaterEqual(results["MSE"], 0.0)
        self.assertTrue(np.isfinite(results["R2"]))

        self.assertLess(results["MSE"], 25.0)

    def test_lasso_regression(self):
        model, y_pred, results = train_lasso_regression(self.data, alpha=0.01)

        self.assertEqual(model.alpha, 0.01)
        self.assertTrue(model.precompute)
        self.assertEqual(len(y_pred), len(self.test_df))
        self.assertTrue(np.isfinite(y_pred).all())

        self.assertGreaterEqual(results["MSE"], 0.0)
        self.assertTrue(np.isfinite(results["R2"]))

        self.assertLess(results["MSE"], 25.0)

    def test_ridge_hyperparameter_tuning(self):
        best_alpha, average_scores = tune_regularization(self.train_df, model_type="ridge")

        self.assertIn(best_alpha, RIDGE_ALPHAS)
        self.assertEqual(len(average_scores), len(RIDGE_ALPHAS))
        self.assertEqual(set(average_scores.keys()), set(RIDGE_ALPHAS))

        self.assertAlmostEqual(average_scores[best_alpha], min(average_scores.values()))

        for mse in average_scores.values():
            self.assertTrue(np.isfinite(mse))
            self.assertGreaterEqual(mse, 0.0)

    def test_lasso_hyperparameter_tuning(self):
        best_alpha, average_scores = tune_regularization(self.train_df, model_type="lasso")

        self.assertIn(best_alpha, LASSO_ALPHAS)
        self.assertEqual(len(average_scores), len(LASSO_ALPHAS))
        self.assertEqual(set(average_scores.keys()), set(LASSO_ALPHAS))

        self.assertAlmostEqual(average_scores[best_alpha], min(average_scores.values()))

        for mse in average_scores.values():
            self.assertTrue(np.isfinite(mse))
            self.assertGreaterEqual(mse, 0.0)

    def test_run_regression_experiments(self):
        results_df, models, predictions, tuning_results = run_regression_experiments(self.train_df, self.test_df)

        self.assertEqual(len(results_df), 7)
        self.assertEqual(len(models), 6)
        self.assertEqual(len(predictions), 7)
        self.assertEqual(len(tuning_results), 4)

        self.assertEqual(list(results_df.columns), ["Model", "Traffic Features", "Alpha", "MSE", "R2"])

        self.assertTrue(np.isfinite(results_df["MSE"]).all())
        self.assertTrue(np.isfinite(results_df["R2"]).all())

        for prediction in predictions.values():
            self.assertEqual(len(prediction), len(self.test_df))
            self.assertTrue(np.isfinite(prediction).all())

        baseline_predictions = predictions["baseline"]

        np.testing.assert_array_equal(baseline_predictions, self.test_df["v_Vel"].to_numpy())

        self.assertEqual(len(results_df[results_df["Traffic Features"] == "With Traffic"]), 3)
        self.assertEqual(len(results_df[results_df["Traffic Features"] == "Without Traffic"]), 3)


if __name__ == "__main__":
    unittest.main()