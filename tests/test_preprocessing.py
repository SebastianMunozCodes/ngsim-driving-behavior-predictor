import unittest

import pandas as pd

from src.preprocessing import preprocess_data


class TestPreprocessing(unittest.TestCase):

    def setUp(self):
        self.df = pd.DataFrame({
            "Vehicle_ID": [2, 1, 1],
            "Frame_ID": [1, 2, 1],
            "Total_Frames": [1, 2, 2],
            "Global_Time": [100, 200, 100],
            "Local_X": [10.0, 20.0, 30.0],
            "Local_Y": ["1,000.5", "2,000.5", "3,000.5"],
            "Global_X": [100.0, 200.0, 300.0],
            "Global_Y": [400.0, 500.0, 600.0],
            "v_length": [15.0, 16.0, 16.0],
            "v_Width": [6.0, 6.0, 6.0],
            "v_Class": [2, 2, 2],
            "v_Vel": [40.0, 45.0, 50.0],
            "v_Acc": [0.0, -1.0, 1.0],
            "Lane_ID": [1, 2, 2],
            "Preceding": ["1,200", "0", "0"],
            "Following": ["0", "1,300", "1,300"],
            "Space_Headway": [20.0, 30.0, 40.0],
            "Time_Headway": ["1.0", "9,999.99", "2.0"],
            "Location": ["US-101"] * 3,
            "O_Zone": [None] * 3
        })

    def test_column_removal(self):
        result = preprocess_data(self.df)

        self.assertNotIn("Location", result.columns)
        self.assertNotIn("O_Zone", result.columns)
        self.assertEqual(result.shape, (3, 18))

    def test_numeric_conversion(self):
        result = preprocess_data(self.df)

        self.assertEqual(result["Local_Y"].dtype, "float64")
        self.assertEqual(result["Preceding"].dtype, "int64")
        self.assertEqual(result["Following"].dtype, "int64")
        self.assertEqual(result["Time_Headway"].dtype, "float64")

        self.assertIn(1200, result["Preceding"].values)
        self.assertIn(9999.99, result["Time_Headway"].values)

    def test_sorting_and_index(self):
        result = preprocess_data(self.df)

        self.assertEqual(result["Vehicle_ID"].tolist(), [1, 1, 2])
        self.assertEqual(result["Global_Time"].tolist(), [100, 200, 100])
        self.assertEqual(result.index.tolist(), [0, 1, 2])

    def test_original_dataframe_unchanged(self):
        original = self.df.copy(deep=True)

        preprocess_data(self.df)

        pd.testing.assert_frame_equal(self.df, original)

    def test_missing_required_column(self):
        self.df = self.df.drop(columns=["Vehicle_ID"])

        with self.assertRaises(ValueError):
            preprocess_data(self.df)

    def test_missing_value(self):
        self.df.loc[0, "v_Vel"] = None

        with self.assertRaises(ValueError):
            preprocess_data(self.df)

    def test_duplicate_observation(self):
        self.df = pd.concat(
            [self.df, self.df.iloc[[0]]],
            ignore_index=True
        )

        with self.assertRaises(ValueError):
            preprocess_data(self.df)

    def test_negative_measurements(self):
        for col in ["v_Vel", "Space_Headway", "Time_Headway"]:
            with self.subTest(column=col):
                invalid_df = self.df.copy()
                invalid_df.loc[0, col] = "-1" if col == "Time_Headway" else -1.0

                with self.assertRaises(ValueError):
                    preprocess_data(invalid_df)

    def test_infinite_value(self):
        self.df.loc[0, "v_Vel"] = float("inf")

        with self.assertRaises(ValueError):
            preprocess_data(self.df)

    def test_invalid_numeric_conversion(self):
        self.df.loc[0, "Local_Y"] = "invalid"

        with self.assertRaises(ValueError):
            preprocess_data(self.df)


if __name__ == "__main__":
    unittest.main()