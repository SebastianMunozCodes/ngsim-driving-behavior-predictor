import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from src.data_loader import load_data


class TestDataLoader(unittest.TestCase):

    def test_valid_csv(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "test.csv"

            expected = pd.DataFrame({
                "Vehicle_ID": [1, 2],
                "v_Vel": [40.0, 45.0]
            })

            expected.to_csv(path, index=False)

            result = load_data(path)

            pd.testing.assert_frame_equal(result, expected)

    def test_missing_file(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "missing.csv"

            with self.assertRaises(FileNotFoundError):
                load_data(path)

    def test_empty_csv(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "empty.csv"
            path.write_text("Vehicle_ID,v_Vel\n")

            with self.assertRaises(pd.errors.EmptyDataError):
                load_data(path)


if __name__ == "__main__":
    unittest.main()