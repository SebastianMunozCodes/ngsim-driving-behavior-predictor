import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split, GroupKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler

CURRENT_FEATURES = [
    "v_Vel",
    "v_Acc",
    "Local_X",
    "Local_Y",
    "Lane_ID",
    "v_length",
    "v_Width",
    "v_Class"
]

HISTORICAL_FEATURES = [
    "speed_lag_1s",
    "speed_lag_2s",
    "speed_lag_3s",
    "acceleration_lag_1s",
    "acceleration_lag_2s",
    "acceleration_lag_3s",
    "speed_change_3s",
    "mean_speed_3s",
    "mean_acceleration_3s",
    "lateral_displacement_3s",
    "recent_lane_change_3s"
]

TRAFFIC_FEATURES = [
    "Space_Headway",
    "Time_Headway",
    "has_preceding_vehicle",
    "has_following_vehicle",
    "preceding_speed",
    "following_speed",
    "preceding_relative_speed",
    "following_relative_speed",
    "preceding_speed_available",
    "following_speed_available"
]

FEATURES_WITHOUT_TRAFFIC = CURRENT_FEATURES + HISTORICAL_FEATURES

FEATURES_WITH_TRAFFIC = CURRENT_FEATURES + HISTORICAL_FEATURES + TRAFFIC_FEATURES

REGRESSION_TARGET = "target_speed_3s"

CLASSIFICATION_TARGET = "target_lane_change_3s"

CATEGORICAL_FEATURES = [
    "Lane_ID",
    "v_Class"
]

BINARY_FEATURES = [
    "recent_lane_change_3s",
    "has_preceding_vehicle",
    "has_following_vehicle",
    "preceding_speed_available",
    "following_speed_available"
]

RANDOM_STATE = 42

TEST_SIZE = 0.20

N_SPLITS = 5

def split_dataset(df: pd.DataFrame):
    vehicle_ids = df["Vehicle_ID"].unique()

    train_vehicle_ids, test_vehicle_ids = train_test_split(
        vehicle_ids,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE
    )

    train_df = df[df["Vehicle_ID"].isin(train_vehicle_ids)].copy()

    test_df = df[df["Vehicle_ID"].isin(test_vehicle_ids)].copy()

    return train_df, test_df

def separate_features_and_targets(df: pd.DataFrame, include_traffic: bool = True):
    if include_traffic:
        features = FEATURES_WITH_TRAFFIC
    else:
        features = FEATURES_WITHOUT_TRAFFIC

    X = df[features].copy()

    y_regression = df[REGRESSION_TARGET].copy()

    y_classification = df[CLASSIFICATION_TARGET].copy()

    return X, y_regression, y_classification

def encode_categorical_features(X_train: pd.DataFrame, X_test: pd.DataFrame):
    X_train = X_train.copy()
    X_test = X_test.copy()

    encoder = OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False
    )

    train_encoded = encoder.fit_transform(
        X_train[CATEGORICAL_FEATURES]
    )

    test_encoded = encoder.transform(
        X_test[CATEGORICAL_FEATURES]
    )

    encoded_columns = encoder.get_feature_names_out(
        CATEGORICAL_FEATURES
    )

    train_encoded_df = pd.DataFrame(
        train_encoded,
        columns=encoded_columns,
        index=X_train.index
    )

    test_encoded_df = pd.DataFrame(
        test_encoded,
        columns=encoded_columns,
        index=X_test.index
    )

    X_train = X_train.drop(columns=CATEGORICAL_FEATURES)
    X_test = X_test.drop(columns=CATEGORICAL_FEATURES)

    X_train = pd.concat([X_train, train_encoded_df], axis=1)
    X_test = pd.concat([X_test, test_encoded_df], axis=1)

    return X_train, X_test, encoder

def standardize_numerical_features(X_train: pd.DataFrame, X_test: pd.DataFrame):
    X_train = X_train.copy()
    X_test = X_test.copy()

    numerical_features = []

    for feature in FEATURES_WITH_TRAFFIC:
        if (
            feature in X_train.columns
            and feature not in CATEGORICAL_FEATURES
            and feature not in BINARY_FEATURES
        ):
            numerical_features.append(feature)

    scaler = StandardScaler()

    X_train[numerical_features] = scaler.fit_transform(
        X_train[numerical_features]
    )

    X_test[numerical_features] = scaler.transform(
        X_test[numerical_features]
    )

    return X_train, X_test, scaler

def create_cross_validation_splits(train_df: pd.DataFrame):
    groups = train_df["Vehicle_ID"]

    cross_validator = GroupKFold(n_splits=N_SPLITS)

    return list(cross_validator.split(train_df, groups=groups))

def prepare_dataset(train_df: pd.DataFrame, test_df: pd.DataFrame, include_traffic: bool = True):
    X_train, y_train_reg, y_train_clf = separate_features_and_targets(
        train_df,
        include_traffic
    )

    X_test, y_test_reg, y_test_clf = separate_features_and_targets(
        test_df,
        include_traffic
    )

    X_train, X_test, encoder = encode_categorical_features(
        X_train,
        X_test
    )

    X_train, X_test, scaler = standardize_numerical_features(
        X_train,
        X_test
    )

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train_reg": y_train_reg,
        "y_test_reg": y_test_reg,
        "y_train_clf": y_train_clf,
        "y_test_clf": y_test_clf,
        "encoder": encoder,
        "scaler": scaler
    }
