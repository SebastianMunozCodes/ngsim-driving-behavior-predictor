import unittest
import pandas as pd
import numpy as np

from src.target_construction import (
    construct_speed_target,
    construct_lane_change_target,
    construct_targets
)


def create_test_trajectory(vehicle_id=1, num_observations=40):
    return pd.DataFrame({
        "Vehicle_ID": [vehicle_id] * num_observations,
        "Global_Time": np.arange(num_observations) * 100,
        "v_Vel": np.arange(num_observations, dtype=float),
        "Lane_ID": [2] * num_observations
    })


class TestTargetConstruction(unittest.TestCase):

    def test_construct_speed_target(self):
        df = create_test_trajectory()

        result = construct_speed_target(df)

        self.assertEqual(result.loc[0, "target_speed_3s"], 30.0)
        self.assertEqual(result.loc[1, "target_speed_3s"], 31.0)
        self.assertEqual(result.loc[9, "target_speed_3s"], 39.0)

    def test_no_lane_change(self):
        df = create_test_trajectory()

        result = construct_lane_change_target(df)

        self.assertEqual(result.loc[0, "target_lane_change_3s"], 0)
        self.assertEqual(result.loc[9, "target_lane_change_3s"], 0)

    def test_single_lane_change(self):
        df = create_test_trajectory()

        df.loc[15:, "Lane_ID"] = 3

        result = construct_lane_change_target(df)

        self.assertEqual(result.loc[0, "target_lane_change_3s"], 1)
        self.assertEqual(result.loc[9, "target_lane_change_3s"], 1)

    def test_multiple_lane_changes(self):
        df = create_test_trajectory()

        df.loc[10:19, "Lane_ID"] = 3

        result = construct_lane_change_target(df)

        self.assertEqual(result.loc[0, "target_lane_change_3s"], 1)

    def test_lane_change_at_window_boundary(self):
        df = create_test_trajectory()

        df.loc[30:, "Lane_ID"] = 3

        result = construct_lane_change_target(df)

        self.assertEqual(result.loc[0, "target_lane_change_3s"], 1)

    def test_lane_change_outside_window(self):
        df = create_test_trajectory()

        df.loc[31:, "Lane_ID"] = 3

        result = construct_lane_change_target(df)

        self.assertEqual(result.loc[0, "target_lane_change_3s"], 0)
        self.assertEqual(result.loc[1, "target_lane_change_3s"], 1)

    def test_lane_change_at_current_timestamp(self):
        df = create_test_trajectory()

        df.loc[5:, "Lane_ID"] = 3

        result = construct_lane_change_target(df)

        self.assertEqual(result.loc[4, "target_lane_change_3s"], 1)
        self.assertEqual(result.loc[5, "target_lane_change_3s"], 0)

    def test_incomplete_future_windows(self):
        df = create_test_trajectory()

        speed_result = construct_speed_target(df)
        lane_result = construct_lane_change_target(df)

        self.assertEqual(speed_result["target_speed_3s"].isna().sum(), 30)
        self.assertEqual(lane_result["target_lane_change_3s"].isna().sum(), 30)

        self.assertTrue(
            speed_result.loc[10:, "target_speed_3s"].isna().all()
        )

        self.assertTrue(
            lane_result.loc[10:, "target_lane_change_3s"].isna().all()
        )

    def test_short_trajectory(self):
        df = create_test_trajectory(num_observations=20)

        result = construct_targets(df)

        self.assertTrue(result.empty)

    def test_minimum_valid_trajectory(self):
        df = create_test_trajectory(num_observations=31)

        result = construct_targets(df)

        self.assertEqual(len(result), 1)
        self.assertEqual(result.loc[0, "target_speed_3s"], 30.0)
        self.assertEqual(result.loc[0, "target_lane_change_3s"], 0)

    def test_vehicle_boundaries(self):
        vehicle_1 = create_test_trajectory(vehicle_id=1)
        vehicle_2 = create_test_trajectory(vehicle_id=2)

        vehicle_2["v_Vel"] += 100
        vehicle_2["Lane_ID"] = 5

        df = pd.concat([vehicle_1, vehicle_2], ignore_index=True)

        speed_result = construct_speed_target(df)
        lane_result = construct_lane_change_target(df)

        self.assertEqual(speed_result.loc[0, "target_speed_3s"], 30.0)
        self.assertEqual(speed_result.loc[40, "target_speed_3s"], 130.0)

        self.assertTrue(
            speed_result.loc[10:39, "target_speed_3s"].isna().all()
        )

        self.assertTrue(
            lane_result.loc[10:39, "target_lane_change_3s"].isna().all()
        )

        self.assertEqual(lane_result.loc[0, "target_lane_change_3s"], 0)
        self.assertEqual(lane_result.loc[40, "target_lane_change_3s"], 0)

    def test_invalid_prediction_horizon(self):
        df = create_test_trajectory()

        df.loc[30:, "Global_Time"] += 100

        speed_result = construct_speed_target(df)
        lane_result = construct_lane_change_target(df)

        self.assertTrue(pd.isna(speed_result.loc[0, "target_speed_3s"]))
        self.assertTrue(pd.isna(lane_result.loc[0, "target_lane_change_3s"]))

    def test_construct_targets(self):
        df = create_test_trajectory()

        df.loc[15:, "Lane_ID"] = 3

        result = construct_targets(df)

        self.assertEqual(result.shape, (10, 6))
        self.assertIn("target_speed_3s", result.columns)
        self.assertIn("target_lane_change_3s", result.columns)
        self.assertEqual(result.isna().sum().sum(), 0)

        self.assertEqual(result.loc[0, "target_speed_3s"], 30.0)
        self.assertEqual(result.loc[0, "target_lane_change_3s"], 1)

        self.assertTrue(
            result["target_lane_change_3s"].isin([0, 1]).all()
        )

        self.assertTrue(
            pd.api.types.is_integer_dtype(result["target_lane_change_3s"])
        )

    def test_original_dataframe_preserved(self):
        df = create_test_trajectory()
        original_df = df.copy()

        construct_speed_target(df)
        construct_lane_change_target(df)
        construct_targets(df)

        pd.testing.assert_frame_equal(df, original_df)


if __name__ == "__main__":
    unittest.main()