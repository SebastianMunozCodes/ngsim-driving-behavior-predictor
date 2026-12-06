import unittest
import pandas as pd
import numpy as np

from src.feature_engineering import (
    construct_historical_features,
    construct_driving_behavior_features,
    construct_traffic_features,
    engineer_features
)


def create_test_trajectory(vehicle_id=1, num_observations=40):
    return pd.DataFrame({
        "Vehicle_ID": [vehicle_id] * num_observations,
        "Global_Time": np.arange(num_observations) * 100,
        "v_Vel": np.arange(num_observations, dtype=float),
        "v_Acc": np.arange(num_observations, dtype=float) / 10,
        "Local_X": np.arange(num_observations, dtype=float),
        "Lane_ID": [2] * num_observations,
        "Preceding": [0] * num_observations,
        "Following": [0] * num_observations
    })


class TestFeatureEngineering(unittest.TestCase):

    def test_historical_features(self):
        df = create_test_trajectory()

        result = construct_historical_features(df)

        self.assertEqual(result.loc[30, "speed_lag_1s"], 20.0)
        self.assertEqual(result.loc[30, "speed_lag_2s"], 10.0)
        self.assertEqual(result.loc[30, "speed_lag_3s"], 0.0)

        self.assertAlmostEqual(result.loc[30, "acceleration_lag_1s"], 2.0)
        self.assertAlmostEqual(result.loc[30, "acceleration_lag_2s"], 1.0)
        self.assertAlmostEqual(result.loc[30, "acceleration_lag_3s"], 0.0)

    def test_driving_behavior_features(self):
        df = create_test_trajectory()

        df.loc[10:19, "Lane_ID"] = 3

        result = construct_historical_features(df)
        result = construct_driving_behavior_features(result)

        self.assertEqual(result.loc[30, "speed_change_3s"], 30.0)
        self.assertAlmostEqual(result.loc[30, "mean_speed_3s"], 15.0)
        self.assertAlmostEqual(result.loc[30, "mean_acceleration_3s"], 1.5)
        self.assertEqual(result.loc[30, "lateral_displacement_3s"], 30.0)
        self.assertEqual(result.loc[30, "recent_lane_change_3s"], 1)

    def test_vehicle_boundaries(self):
        vehicle_1 = create_test_trajectory(vehicle_id=1)
        vehicle_2 = create_test_trajectory(vehicle_id=2)

        vehicle_2["v_Vel"] += 100

        df = pd.concat([vehicle_1, vehicle_2], ignore_index=True)

        result = construct_historical_features(df)

        self.assertTrue(pd.isna(result.loc[40, "speed_lag_1s"]))
        self.assertTrue(pd.isna(result.loc[49, "speed_lag_1s"]))

        self.assertEqual(result.loc[50, "speed_lag_1s"], 100.0)
        self.assertEqual(result.loc[70, "speed_lag_3s"], 100.0)

    def test_traffic_features(self):
        vehicle_1 = create_test_trajectory(vehicle_id=1)
        vehicle_2 = create_test_trajectory(vehicle_id=2)
        vehicle_3 = create_test_trajectory(vehicle_id=3)

        vehicle_1["Preceding"] = 2
        vehicle_1["Following"] = 3

        vehicle_2["v_Vel"] -= 5
        vehicle_3["v_Vel"] += 5

        df = pd.concat(
            [vehicle_1, vehicle_2, vehicle_3],
            ignore_index=True
        )

        result = construct_traffic_features(df)

        self.assertEqual(result.loc[30, "has_preceding_vehicle"], 1)
        self.assertEqual(result.loc[30, "has_following_vehicle"], 1)

        self.assertEqual(result.loc[30, "preceding_speed"], 25.0)
        self.assertEqual(result.loc[30, "following_speed"], 35.0)

        self.assertEqual(result.loc[30, "preceding_relative_speed"], 5.0)
        self.assertEqual(result.loc[30, "following_relative_speed"], 5.0)

        self.assertEqual(len(result), len(df))

    def test_missing_information(self):
        df = create_test_trajectory()
        original_df = df.copy()

        df.loc[30, "Preceding"] = 999

        result = engineer_features(df)

        self.assertEqual(result.shape, (10, 27))
        self.assertEqual(result.isna().sum().sum(), 0)
        self.assertEqual(result.loc[0, "Global_Time"], 3000)

        self.assertEqual(result.loc[0, "has_preceding_vehicle"], 1)
        self.assertEqual(result.loc[0, "preceding_speed_available"], 0)
        self.assertEqual(result.loc[0, "preceding_speed"], 0)

        self.assertEqual(result.loc[1, "has_preceding_vehicle"], 0)
        self.assertEqual(result.loc[1, "preceding_speed_available"], 0)

        self.assertEqual(result.loc[0, "following_speed_available"], 0)
        self.assertEqual(result.loc[0, "following_speed"], 0)

        pd.testing.assert_frame_equal(
            engineer_features(original_df).drop(
                columns=[c for c in result.columns
                         if c not in original_df.columns]
            ),
            original_df.iloc[30:].reset_index(drop=True)
        )

    def test_no_future_data_leakage(self):
        df = create_test_trajectory()

        modified_df = df.copy()

        modified_df.loc[31:, "v_Vel"] = 999
        modified_df.loc[31:, "v_Acc"] = 999
        modified_df.loc[31:, "Local_X"] = 999
        modified_df.loc[31:, "Lane_ID"] = 8

        original_result = engineer_features(df)
        modified_result = engineer_features(modified_df)

        pd.testing.assert_series_equal(
            original_result.iloc[0],
            modified_result.iloc[0]
        )


if __name__ == "__main__":
    unittest.main()