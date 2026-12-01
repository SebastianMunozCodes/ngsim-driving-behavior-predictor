import pandas as pd


def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean, validate, and organize NGSIM vehicle trajectory data.

    Removes unnecessary columns, corrects numerical formatting,
    validates data integrity, and sorts observations by vehicle ID
    and timestamp.

    Parameters
    ----------
    df : pd.DataFrame
        Raw NGSIM vehicle trajectory dataset.

    Returns
    -------
    pd.DataFrame
        Cleaned and validated dataset with numerical data types,
        chronologically ordered vehicle trajectories, and a reset index.

    Raises
    ------
    ValueError
        If required columns are missing, numerical conversion fails,
        or invalid observations are detected.
    """
    # Preserve the original DataFrame
    df = df.copy(deep=True)

    # Remove completely empty and redundant columns
    df = df.dropna(axis=1, how="all")
    df = df.drop(columns=["Location"], errors="ignore")

    # Validate required columns
    required_cols = {
        "Vehicle_ID", "Frame_ID", "Total_Frames", "Global_Time",
        "Local_X", "Local_Y", "Global_X", "Global_Y",
        "v_length", "v_Width", "v_Class", "v_Vel", "v_Acc",
        "Lane_ID", "Preceding", "Following", "Space_Headway",
        "Time_Headway"
    }

    missing_cols = required_cols - set(df.columns)

    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    # Remove thousands separators and convert numerical columns
    numeric_cols = ["Local_Y", "Preceding", "Following", "Time_Headway"]

    for col in numeric_cols:
        converted = pd.to_numeric(
            df[col].astype(str).str.replace(",", "", regex=False),
            errors="raise"
        )
        df[col] = converted

    # Validate data integrity
    validations = {
        "Missing values detected":
            df.isna().any(axis=None),

        "Duplicate vehicle-timestamp pairs detected":
            df.duplicated(subset=["Vehicle_ID", "Global_Time"]).any(),

        "Negative speeds detected":
            (df["v_Vel"] < 0).any(),

        "Negative space headway detected":
            (df["Space_Headway"] < 0).any(),

        "Negative time headway detected":
            (df["Time_Headway"] < 0).any(),

        "Infinite values detected":
            df.isin([float("inf"), float("-inf")]).any(axis=None)
    }

    for message, failed in validations.items():
        if failed:
            raise ValueError(message)

    print("All data validation checks passed.")

    # Organize vehicle trajectories chronologically and reset the index
    df = df.sort_values(by=["Vehicle_ID", "Global_Time"]).reset_index(drop=True)

    return df