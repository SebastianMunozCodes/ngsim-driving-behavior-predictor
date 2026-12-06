import pandas as pd
import numpy as np


def construct_speed_target(df: pd.DataFrame) -> pd.DataFrame:
    """
    Construct a regression target representing vehicle speed
    exactly three seconds into the future.
    """
    df = df.copy()

    # Retrieve vehicle speed 30 observations into the future
    df["target_speed_3s"] = df.groupby("Vehicle_ID")["v_Vel"].shift(-30)

    # Retrieve the corresponding future timestamp
    future_time = df.groupby("Vehicle_ID")["Global_Time"].shift(-30)

    # Ensure the prediction horizon is exactly three seconds
    valid_window = (future_time - df["Global_Time"]) == 3000

    # Mark observations without valid future timestamps as missing
    df.loc[~valid_window, "target_speed_3s"] = np.nan

    return df

def construct_lane_change_target(df: pd.DataFrame) -> pd.DataFrame:
    """
    Construct a binary classification target indicating whether
    a vehicle changes its recorded lane ID within the next three seconds.
    """
    df = df.copy()

    # Identify lane transitions within each vehicle trajectory
    previous_lane = df.groupby("Vehicle_ID")["Lane_ID"].shift(1)

    lane_change = (
        previous_lane.notna() &
        (df["Lane_ID"] != previous_lane)
    )

    # Initialize classification targets
    df["target_lane_change_3s"] = False

    # Check each of the next 30 observations for a lane transition
    for i in range(1, 31):
        future_change = lane_change.groupby(df["Vehicle_ID"]).shift(-i)

        df["target_lane_change_3s"] = (
            df["target_lane_change_3s"] | future_change.fillna(False)
        )

    # Convert boolean targets to numerical values
    df["target_lane_change_3s"] = df["target_lane_change_3s"].astype(int)

    # Validate the prediction horizon
    future_time = df.groupby("Vehicle_ID")["Global_Time"].shift(-30)

    valid_window = (future_time - df["Global_Time"]) == 3000

    # Mark incomplete future windows as missing
    df.loc[~valid_window, "target_lane_change_3s"] = np.nan

    return df

def construct_targets(df: pd.DataFrame) -> pd.DataFrame:
    """
    Construct regression and classification targets and remove
    observations without a complete three-second future window.
    """
    df = construct_speed_target(df)
    df = construct_lane_change_target(df)

    # Remove observations with incomplete future windows
    df = df.dropna(subset=[
        "target_speed_3s",
        "target_lane_change_3s"
    ]).reset_index(drop=True)

    # Convert classification targets to integers
    df["target_lane_change_3s"] = df["target_lane_change_3s"].astype(int)

    return df