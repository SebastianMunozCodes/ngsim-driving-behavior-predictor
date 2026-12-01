from pathlib import Path
import pandas as pd

def load_data(file_path: str | Path) -> pd.DataFrame:
    path = Path(file_path)

    if not path.is_file():
        raise FileNotFoundError(f"Could not find file at: {path}")

    df = pd.read_csv(path, low_memory=False)

    if df.empty:
        raise pd.errors.EmptyDataError("The DataFrame contains no rows of data")

    return df

"""
Load a CSV into the Pandas DataFrame

Raises FileNotFoundError if the file does not exists and 
EmptyDataError if the file contains no data
"""