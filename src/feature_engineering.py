import pandas as pd
import numpy as np


def construct_historical_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    for seconds in range(1, 4):
        intervals = seconds * 10

        df[f"speed_lag_{seconds}s"] = (
            df.groupby("Vehicle_ID")["v_Vel"].shift(intervals)
        )

        df[f"acceleration_lag_{seconds}s"] = (
            df.groupby("Vehicle_ID")["v_Acc"].shift(intervals)
        )

    return df

def construct_driving_behavior_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["speed_change_3s"] = df["v_Vel"] - df["speed_lag_3s"]

    speed_sum = df["v_Vel"].copy()
    acceleration_sum = df["v_Acc"].copy()

    for i in range(1, 31):
        speed_sum += df.groupby("Vehicle_ID")["v_Vel"].shift(i)
        acceleration_sum += df.groupby("Vehicle_ID")["v_Acc"].shift(i)

    df["mean_speed_3s"] = speed_sum / 31
    df["mean_acceleration_3s"] = acceleration_sum / 31

    previous_position = df.groupby("Vehicle_ID")["Local_X"].shift(30)

    df["lateral_displacement_3s"] = df["Local_X"] - previous_position

    previous_lane = df.groupby("Vehicle_ID")["Lane_ID"].shift(1)

    lane_change = (
        previous_lane.notna() &
        (df["Lane_ID"] != previous_lane)
    )

    df["recent_lane_change_3s"] = lane_change.copy()

    for i in range(1, 30):
        past_change = lane_change.groupby(df["Vehicle_ID"]).shift(i)

        df["recent_lane_change_3s"] = (
            df["recent_lane_change_3s"] | past_change.fillna(False)
        )

    df["recent_lane_change_3s"] = df["recent_lane_change_3s"].astype(int)

    df.loc[df["speed_lag_3s"].isna(), "recent_lane_change_3s"] = np.nan

    return df

def construct_traffic_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    vehicle_speeds = df[["Vehicle_ID", "Global_Time", "v_Vel"]].copy()

    preceding_speeds = vehicle_speeds.rename(columns={
        "Vehicle_ID": "Preceding",
        "v_Vel": "preceding_speed"
    })

    following_speeds = vehicle_speeds.rename(columns={
        "Vehicle_ID": "Following",
        "v_Vel": "following_speed"
    })

    df = df.merge(
        preceding_speeds,
        on=["Preceding", "Global_Time"],
        how="left",
        validate="many_to_one"
    )

    df = df.merge(
        following_speeds,
        on=["Following", "Global_Time"],
        how="left",
        validate="many_to_one"
    )

    df["has_preceding_vehicle"] = (df["Preceding"] != 0).astype(int)
    df["has_following_vehicle"] = (df["Following"] != 0).astype(int)

    df["preceding_relative_speed"] = (
        df["v_Vel"] - df["preceding_speed"]
    )

    df["following_relative_speed"] = (
        df["following_speed"] - df["v_Vel"]
    )

    return df

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = construct_historical_features(df)
    df = construct_driving_behavior_features(df)
    df = construct_traffic_features(df)

    df["preceding_speed_available"] = df["preceding_speed"].notna().astype(int)
    df["following_speed_available"] = df["following_speed"].notna().astype(int)

    traffic_columns = [
        "preceding_speed",
        "following_speed",
        "preceding_relative_speed",
        "following_relative_speed"
    ]

    df[traffic_columns] = df[traffic_columns].fillna(0)

    df = df.dropna(subset=["speed_lag_3s"]).reset_index(drop=True)

    df["recent_lane_change_3s"] = df["recent_lane_change_3s"].astype(int)

    return df