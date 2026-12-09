import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import tensorflow as tf

from src.dataset_preparation import FEATURES_WITH_TRAFFIC, prepare_dataset, REGRESSION_TARGET, CLASSIFICATION_TARGET
from src.neural_network_models import (
    split_validation_dataset,
    build_regression_model,
    build_classification_model,
    calculate_class_weights,
    create_early_stopping,
    standardize_regression_targets,
    train_neural_network_regression,
    train_neural_network_classification,
    retrain_neural_network_regression,
    retrain_neural_network_classification,
    run_neural_network_experiments
)


class TestNeuralNetworkModels(unittest.TestCase):

    def setUp(self):
        rng = np.random.default_rng(42)

        number_of_vehicles = 20
        observations_per_vehicle = 10
        number_of_observations = number_of_vehicles * observations_per_vehicle

        self.df = pd.DataFrame({
            feature: rng.normal(size=number_of_observations)
            for feature in FEATURES_WITH_TRAFFIC
        })

        self.df["Vehicle_ID"] = np.repeat(np.arange(1, number_of_vehicles + 1), observations_per_vehicle)
        self.df["Global_Time"] = np.tile(np.arange(observations_per_vehicle) * 100, number_of_vehicles)

        self.df["Lane_ID"] = rng.integers(1, 6, number_of_observations)
        self.df["v_Class"] = rng.integers(1, 4, number_of_observations)

        binary_features = [
            "recent_lane_change_3s",
            "has_preceding_vehicle",
            "has_following_vehicle",
            "preceding_speed_available",
            "following_speed_available"
        ]

        for feature in binary_features:
            self.df[feature] = rng.integers(0, 2, number_of_observations)

        self.df[REGRESSION_TARGET] = 40 + 2 * self.df["v_Vel"] + self.df["v_Acc"]
        self.df[CLASSIFICATION_TARGET] = np.tile([0, 0, 0, 0, 1, 0, 0, 0, 0, 1], number_of_vehicles)

        self.train_df = self.df[self.df["Vehicle_ID"] <= 16].copy()
        self.test_df = self.df[self.df["Vehicle_ID"] > 16].copy()

        self.data = prepare_dataset(self.train_df, self.test_df, include_traffic=True)

    def tearDown(self):
        tf.keras.backend.clear_session()

    def test_validation_split(self):
        training_df, validation_df = split_validation_dataset(self.train_df)

        training_vehicles = set(training_df["Vehicle_ID"])
        validation_vehicles = set(validation_df["Vehicle_ID"])

        self.assertEqual(len(training_vehicles.intersection(validation_vehicles)), 0)
        self.assertEqual(len(training_df) + len(validation_df), len(self.train_df))
        self.assertEqual(training_vehicles.union(validation_vehicles), set(self.train_df["Vehicle_ID"]))

    def test_regression_architecture(self):
        model = build_regression_model(28)

        self.assertEqual(model.input_shape, (None, 28))
        self.assertEqual(model.output_shape, (None, 1))
        self.assertEqual(len(model.layers), 3)
        self.assertEqual(model.layers[0].units, 64)
        self.assertEqual(model.layers[1].units, 32)
        self.assertEqual(model.layers[2].units, 1)
        self.assertEqual(model.layers[0].activation.__name__, "relu")
        self.assertEqual(model.layers[1].activation.__name__, "relu")
        self.assertEqual(model.layers[2].activation.__name__, "linear")

    def test_classification_architecture(self):
        model = build_classification_model(28)

        self.assertEqual(model.input_shape, (None, 28))
        self.assertEqual(model.output_shape, (None, 1))
        self.assertEqual(len(model.layers), 3)
        self.assertEqual(model.layers[0].units, 64)
        self.assertEqual(model.layers[1].units, 32)
        self.assertEqual(model.layers[2].units, 1)
        self.assertEqual(model.layers[2].activation.__name__, "sigmoid")

    def test_model_parameter_counts(self):
        for input_dim, expected_parameters in [(28, 3969), (38, 4609)]:
            regression_model = build_regression_model(input_dim)
            classification_model = build_classification_model(input_dim)

            self.assertEqual(regression_model.count_params(), expected_parameters)
            self.assertEqual(classification_model.count_params(), expected_parameters)

    def test_balanced_class_weights(self):
        y_train = np.array([0, 0, 0, 0, 1])

        weights = calculate_class_weights(y_train)

        self.assertAlmostEqual(weights[0], 0.625)
        self.assertAlmostEqual(weights[1], 2.5)
        self.assertGreater(weights[1], weights[0])

    def test_equal_class_weights(self):
        y_train = np.array([0, 0, 1, 1])

        weights = calculate_class_weights(y_train)

        self.assertAlmostEqual(weights[0], 1.0)
        self.assertAlmostEqual(weights[1], 1.0)

    def test_early_stopping_configuration(self):
        callback = create_early_stopping()

        self.assertEqual(callback.monitor, "val_loss")
        self.assertEqual(callback.patience, 5)
        self.assertTrue(callback.restore_best_weights)

    def test_regression_target_standardization(self):
        y_train = np.array([10.0, 20.0, 30.0])
        y_validation = np.array([15.0, 25.0])

        train_scaled, validation_scaled, scaler = standardize_regression_targets(y_train, y_validation)

        self.assertAlmostEqual(float(train_scaled.mean()), 0.0, places=6)
        self.assertAlmostEqual(float(train_scaled.std()), 1.0, places=6)

        self.assertEqual(train_scaled.shape, (3, 1))
        self.assertEqual(validation_scaled.shape, (2, 1))
        self.assertEqual(train_scaled.dtype, np.float32)
        self.assertEqual(validation_scaled.dtype, np.float32)

        np.testing.assert_allclose(scaler.inverse_transform(train_scaled).flatten(), y_train, atol=1e-5)
        np.testing.assert_allclose(scaler.inverse_transform(validation_scaled).flatten(), y_validation, atol=1e-5)

    def test_target_scaler_training_only(self):
        y_train = np.array([10.0, 20.0, 30.0])
        y_validation = np.array([100.0, 200.0])

        _train_scaled, validation_scaled, scaler = standardize_regression_targets(y_train, y_validation)

        self.assertAlmostEqual(scaler.mean_[0], 20.0)
        self.assertGreater(validation_scaled.mean(), 5.0)

    @patch("src.neural_network_models.MAX_EPOCHS", 3)
    @patch("src.neural_network_models.BATCH_SIZE", 32)
    def test_regression_training(self):
        model, predictions, results, history, scaler, best_epoch, training_time = train_neural_network_regression(self.data)

        self.assertEqual(predictions.shape, (len(self.test_df),))
        self.assertTrue(np.isfinite(predictions).all())
        self.assertIn("MSE", results)
        self.assertIn("R2", results)
        self.assertGreaterEqual(results["MSE"], 0)
        self.assertIn("loss", history)
        self.assertIn("val_loss", history)
        self.assertGreaterEqual(best_epoch, 1)
        self.assertLessEqual(best_epoch, 3)
        self.assertEqual(best_epoch, int(np.argmin(history["val_loss"])) + 1)
        self.assertGreater(training_time, 0)
        self.assertAlmostEqual(scaler.mean_[0], self.data["y_train_reg"].mean())

    @patch("src.neural_network_models.MAX_EPOCHS", 3)
    @patch("src.neural_network_models.BATCH_SIZE", 32)
    def test_classification_training(self):
        model, predictions, probabilities, results, history, best_epoch, training_time = train_neural_network_classification(self.data)

        self.assertEqual(predictions.shape, (len(self.test_df),))
        self.assertEqual(probabilities.shape, (len(self.test_df),))
        self.assertTrue(np.isfinite(probabilities).all())
        self.assertTrue(np.isin(predictions, [0, 1]).all())
        self.assertTrue((probabilities >= 0).all())
        self.assertTrue((probabilities <= 1).all())

        np.testing.assert_array_equal(predictions, (probabilities >= 0.5).astype(int))

        for metric in ["Accuracy", "Precision", "Recall", "F1"]:
            self.assertIn(metric, results)
            self.assertGreaterEqual(results[metric], 0)
            self.assertLessEqual(results[metric], 1)

        self.assertIn("loss", history)
        self.assertIn("val_loss", history)
        self.assertGreaterEqual(best_epoch, 1)
        self.assertLessEqual(best_epoch, 3)
        self.assertEqual(best_epoch, int(np.argmin(history["val_loss"])) + 1)
        self.assertGreater(training_time, 0)

    @patch("src.neural_network_models.BATCH_SIZE", 32)
    def test_regression_retraining(self):
        model, predictions, results, scaler, training_time = retrain_neural_network_regression(self.data, best_epoch=2)

        self.assertEqual(predictions.shape, (len(self.test_df),))
        self.assertTrue(np.isfinite(predictions).all())
        self.assertIn("MSE", results)
        self.assertIn("R2", results)
        self.assertGreaterEqual(results["MSE"], 0)
        self.assertAlmostEqual(scaler.mean_[0], self.data["y_train_reg"].mean())
        self.assertGreater(training_time, 0)

    @patch("src.neural_network_models.BATCH_SIZE", 32)
    def test_classification_retraining(self):
        model, predictions, probabilities, results, training_time = retrain_neural_network_classification(self.data, best_epoch=2)

        self.assertEqual(predictions.shape, (len(self.test_df),))
        self.assertEqual(probabilities.shape, (len(self.test_df),))
        self.assertTrue(np.isfinite(probabilities).all())
        self.assertTrue(np.isin(predictions, [0, 1]).all())
        self.assertTrue((probabilities >= 0).all())
        self.assertTrue((probabilities <= 1).all())

        np.testing.assert_array_equal(predictions, (probabilities >= 0.5).astype(int))

        self.assertIn("Accuracy", results)
        self.assertIn("Precision", results)
        self.assertIn("Recall", results)
        self.assertIn("F1", results)
        self.assertGreater(training_time, 0)

    @patch("src.neural_network_models.MAX_EPOCHS", 2)
    @patch("src.neural_network_models.BATCH_SIZE", 32)
    def test_run_neural_network_experiments(self):
        results = run_neural_network_experiments(self.train_df, self.test_df)

        self.assertEqual(len(results["regression_results"]), 2)
        self.assertEqual(len(results["classification_results"]), 2)
        self.assertEqual(len(results["validation_results"]), 4)
        self.assertEqual(len(results["trained_models"]), 4)
        self.assertEqual(len(results["predictions"]), 4)
        self.assertEqual(len(results["training_histories"]), 4)
        self.assertEqual(len(results["classification_probabilities"]), 2)
        self.assertEqual(len(results["target_scalers"]), 2)
        self.assertEqual(len(results["preprocessing_objects"]), 2)
        self.assertGreater(results["total_time"], 0)

        expected_configurations = {"Without Traffic", "With Traffic"}

        self.assertEqual(set(results["regression_results"]["Traffic Features"]), expected_configurations)
        self.assertEqual(set(results["classification_results"]["Traffic Features"]), expected_configurations)

        for predictions in results["predictions"].values():
            self.assertEqual(len(predictions), len(self.test_df))
            self.assertTrue(np.isfinite(predictions).all())

        for scores in results["classification_probabilities"].values():
            self.assertTrue((scores >= 0).all())
            self.assertTrue((scores <= 1).all())

        for history in results["training_histories"].values():
            self.assertIn("loss", history)
            self.assertIn("val_loss", history)
            self.assertLessEqual(len(history["loss"]), 2)


if __name__ == "__main__":
    unittest.main()