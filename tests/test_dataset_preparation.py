import unittest
import pandas as pd
import numpy as np

from src.dataset_preparation import (
    FEATURES_WITH_TRAFFIC,
    FEATURES_WITHOUT_TRAFFIC,
    REGRESSION_TARGET,
    CLASSIFICATION_TARGET,
    split_dataset,
    separate_features_and_targets,
    encode_categorical_features,
    standardize_numerical_features,
    create_cross_validation_splits,
    prepare_dataset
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

class TestDatasetPreparation(unittest.TestCase):

    def test_vehicle_split(self):
        df = create_test_dataset()

        train_df, test_df = split_dataset(df)

        train_vehicles = set(train_df["Vehicle_ID"])
        test_vehicles = set(test_df["Vehicle_ID"])

        self.assertEqual(len(train_vehicles), 8)
        self.assertEqual(len(test_vehicles), 2)
        self.assertEqual(len(train_vehicles & test_vehicles), 0)
        self.assertEqual(len(train_df) + len(test_df), len(df))

        self.assertEqual(
            train_vehicles | test_vehicles,
            set(df["Vehicle_ID"])
        )

    def test_feature_selection(self):
        df = create_test_dataset()

        X_with, _, _ = separate_features_and_targets(
            df, include_traffic=True
        )

        X_without, _, _ = separate_features_and_targets(
            df, include_traffic=False
        )

        self.assertEqual(X_with.shape[1], 29)
        self.assertEqual(X_without.shape[1], 19)

        self.assertEqual(
            list(X_with.columns),
            FEATURES_WITH_TRAFFIC
        )

        self.assertEqual(
            list(X_without.columns),
            FEATURES_WITHOUT_TRAFFIC
        )

        self.assertNotIn("Vehicle_ID", X_with.columns)
        self.assertNotIn(REGRESSION_TARGET, X_with.columns)
        self.assertNotIn(CLASSIFICATION_TARGET, X_with.columns)

    def test_target_separation(self):
        df = create_test_dataset()

        X, y_regression, y_classification = (
            separate_features_and_targets(df)
        )

        pd.testing.assert_series_equal(
            y_regression,
            df[REGRESSION_TARGET]
        )

        pd.testing.assert_series_equal(
            y_classification,
            df[CLASSIFICATION_TARGET]
        )

        self.assertTrue(X.index.equals(y_regression.index))
        self.assertTrue(X.index.equals(y_classification.index))

    def test_categorical_encoding(self):
        X_train = pd.DataFrame({
            "Lane_ID": [1, 2, 3],
            "v_Class": [1, 2, 1],
            "v_Vel": [40.0, 50.0, 60.0]
        })

        X_test = pd.DataFrame({
            "Lane_ID": [1, 4],
            "v_Class": [1, 3],
            "v_Vel": [45.0, 55.0]
        })

        train_encoded, test_encoded, encoder = (
            encode_categorical_features(X_train, X_test)
        )

        self.assertTrue(
            train_encoded.columns.equals(test_encoded.columns)
        )

        self.assertNotIn("Lane_ID", train_encoded.columns)
        self.assertNotIn("v_Class", train_encoded.columns)
        self.assertNotIn("Lane_ID_4", test_encoded.columns)
        self.assertNotIn("v_Class_3", test_encoded.columns)

        self.assertEqual(
            test_encoded.loc[1, ["Lane_ID_1", "Lane_ID_2", "Lane_ID_3"]].sum(), 0
        )

        self.assertEqual(test_encoded.isna().sum().sum(), 0)

    def test_numerical_standardization(self):
        X_train = pd.DataFrame({
            "v_Vel": [10.0, 20.0, 30.0],
            "recent_lane_change_3s": [0, 1, 0]
        })

        X_test = pd.DataFrame({
            "v_Vel": [40.0, 50.0],
            "recent_lane_change_3s": [1, 0]
        })

        train_scaled, test_scaled, scaler = (
            standardize_numerical_features(X_train, X_test)
        )

        self.assertAlmostEqual(
            train_scaled["v_Vel"].mean(), 0.0
        )

        self.assertAlmostEqual(
            train_scaled["v_Vel"].std(ddof=0), 1.0
        )

        self.assertAlmostEqual(
            test_scaled.loc[0, "v_Vel"],
            (40.0 - 20.0) / X_train["v_Vel"].std(ddof=0)
        )

        self.assertAlmostEqual(scaler.mean_[0], 20.0)

        pd.testing.assert_series_equal(
            train_scaled["recent_lane_change_3s"], X_train["recent_lane_change_3s"]
        )

    def test_grouped_cross_validation(self):
        df = create_test_dataset()

        train_df, test_df = split_dataset(df)

        cv_splits = create_cross_validation_splits(train_df)

        self.assertEqual(len(cv_splits), 5)

        all_validation_indices = []

        for train_indices, validation_indices in cv_splits:
            fold_train = train_df.iloc[train_indices]
            fold_validation = train_df.iloc[validation_indices]

            train_vehicles = set(fold_train["Vehicle_ID"])
            validation_vehicles = set(fold_validation["Vehicle_ID"])

            self.assertEqual(
                len(train_vehicles & validation_vehicles), 0
            )

            self.assertEqual(
                len(validation_vehicles & set(test_df["Vehicle_ID"])), 0
            )

            all_validation_indices.extend(validation_indices)

        self.assertEqual(
            sorted(all_validation_indices),
            list(range(len(train_df)))
        )

    def test_prepare_dataset(self):
        df = create_test_dataset()

        train_df, test_df = split_dataset(df)

        with_traffic = prepare_dataset(
            train_df, test_df, include_traffic=True
        )

        without_traffic = prepare_dataset(
            train_df, test_df, include_traffic=False
        )

        for data in [with_traffic, without_traffic]:
            self.assertEqual(len(data["X_train"]), len(train_df))
            self.assertEqual(len(data["X_test"]), len(test_df))

            self.assertEqual(data["X_train"].isna().sum().sum(), 0)
            self.assertEqual(data["X_test"].isna().sum().sum(), 0)

            self.assertTrue(
                data["X_train"].columns.equals(data["X_test"].columns)
            )

            self.assertTrue(
                data["X_train"].index.equals(data["y_train_reg"].index)
            )

            self.assertTrue(
                data["X_test"].index.equals(data["y_test_clf"].index)
            )

        self.assertEqual(
            with_traffic["X_train"].shape[1] - without_traffic["X_train"].shape[1], 10
        )

        pd.testing.assert_series_equal(
            with_traffic["y_test_reg"], without_traffic["y_test_reg"]
        )

        pd.testing.assert_series_equal(
            with_traffic["y_test_clf"], without_traffic["y_test_clf"]
        )


if __name__ == "__main__":
    unittest.main()