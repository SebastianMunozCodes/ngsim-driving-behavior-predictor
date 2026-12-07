from pathlib import Path

from src.data_loader import load_data
from src.preprocessing import preprocess_data
from src.target_construction import construct_targets
from src.feature_engineering import engineer_features
from src.dataset_preparation import (
    split_dataset,
    prepare_dataset,
    create_cross_validation_splits
)

def main():
    project_root = Path(__file__).resolve().parent

    raw_data_path = project_root / "data" / "raw" / "ngsim_us101.csv"
    processed_data_path = (project_root / "data" / "processed" / "ngsim_us101_cleaned.csv")
    labeled_data_path = project_root / "data" / "processed" / "ngsim_us101_labeled.csv"

    # Load raw dataset
    print("Loading raw dataset...")
    df = load_data(raw_data_path)
    print(f"Raw dataset shape: {df.shape}")

    # Preprocess dataset
    print("\nPreprocessing dataset...")
    df = preprocess_data(df)
    print(f"Processed dataset shape: {df.shape}")

    # Export cleaned dataset
    df.to_csv(processed_data_path, index=False)
    print("\nData preprocessing completed successfully.")

    # Verify exported dataset
    cleaned_df = load_data(processed_data_path)

    print("\nExport Verification:")
    print("Shape:", cleaned_df.shape)
    print("Unique vehicles:", cleaned_df["Vehicle_ID"].nunique())
    print("Missing values:", cleaned_df.isna().sum().sum())
    print("Duplicate observations:",
        cleaned_df.duplicated(subset=["Vehicle_ID", "Global_Time"]).sum())

    cleaned_df.info()

    # Construct prediction targets
    print("\nConstructing prediction targets...")
    labeled_df = construct_targets(cleaned_df)

    print("Labeled dataset shape:", labeled_df.shape)
    print("Observations removed:", len(cleaned_df) - len(labeled_df))
    print("Missing values:", labeled_df.isna().sum().sum())

    # Examine regression target
    print("\nRegression Target Summary:")
    print(labeled_df["target_speed_3s"].describe())

    # Examine classification target distribution
    print("\nClassification Target Distribution:")
    print(labeled_df["target_lane_change_3s"].value_counts())

    print("\nClassification Target Proportions:")
    print(labeled_df["target_lane_change_3s"].value_counts(normalize=True))

    # Export labeled dataset
    labeled_df.to_csv(labeled_data_path, index=False)
    print("\nPrediction target construction completed successfully.")

    # Construct engineered features
    print("\nEngineering features...")
    featured_df = engineer_features(cleaned_df)

    print("Feature-engineered dataset shape:", featured_df.shape)
    print("Engineered features:", featured_df.shape[1] - cleaned_df.shape[1])

    # Combine engineered features with prediction targets
    final_df = featured_df.merge(
        labeled_df[[
            "Vehicle_ID",
            "Global_Time",
            "target_speed_3s",
            "target_lane_change_3s"
        ]],
        on=["Vehicle_ID", "Global_Time"],
        how="inner",
        validate="one_to_one"
    )

    # Verify final dataset
    print("\nFinal Dataset Verification:")
    print("Shape:", final_df.shape)
    print("Unique vehicles:", final_df["Vehicle_ID"].nunique())
    print("Observations removed:", len(cleaned_df) - len(final_df))
    print("Missing values:", final_df.isna().sum().sum())
    print("Duplicate observations:",
        final_df.duplicated(subset=["Vehicle_ID", "Global_Time"]).sum())

    print("\nFinal Classification Target Distribution:")
    print(final_df["target_lane_change_3s"].value_counts())

    print("\nFinal Classification Target Proportions:")
    print(final_df["target_lane_change_3s"].value_counts(normalize=True))

    print("\nFeature engineering completed successfully.")

    # Split dataset by vehicle
    print("\nSplitting dataset into training and testing sets...")
    train_df, test_df = split_dataset(final_df)

    print("Training observations:", len(train_df))
    print("Testing observations:", len(test_df))

    print("Training vehicles:", train_df["Vehicle_ID"].nunique())
    print("Testing vehicles:", test_df["Vehicle_ID"].nunique())

    # Verify vehicle separation
    train_vehicles = set(train_df["Vehicle_ID"])
    test_vehicles = set(test_df["Vehicle_ID"])

    overlapping_vehicles = train_vehicles.intersection(test_vehicles)

    print("Overlapping vehicles:", len(overlapping_vehicles))

    assert len(overlapping_vehicles) == 0
    assert len(train_df) + len(test_df) == len(final_df)

    # Prepare dataset with surrounding traffic features
    print("\nPreparing dataset with traffic features...")

    data_with_traffic = prepare_dataset(
        train_df,
        test_df,
        include_traffic=True
    )

    print("X_train shape:", data_with_traffic["X_train"].shape)
    print("X_test shape:", data_with_traffic["X_test"].shape)

    # Prepare dataset without surrounding traffic features
    print("\nPreparing dataset without traffic features...")

    data_without_traffic = prepare_dataset(
        train_df,
        test_df,
        include_traffic=False
    )

    print("X_train shape:", data_without_traffic["X_train"].shape)
    print("X_test shape:", data_without_traffic["X_test"].shape)

    # Verify prepared datasets
    print("\nPrepared Dataset Verification:")

    for name, data in [
        ("With traffic", data_with_traffic),
        ("Without traffic", data_without_traffic)
    ]:
        print(f"\n{name}:")

        print("Training missing values:",
              data["X_train"].isna().sum().sum())

        print("Testing missing values:",
              data["X_test"].isna().sum().sum())

        print("Regression training targets:",
              data["y_train_reg"].shape)

        print("Regression testing targets:",
              data["y_test_reg"].shape)

        print("Classification training targets:",
              data["y_train_clf"].shape)

        print("Classification testing targets:",
              data["y_test_clf"].shape)

        print("Matching feature columns:",
              data["X_train"].columns.equals(
                  data["X_test"].columns
              ))

    # Examine classification target distributions
    print("\nTraining Classification Target Proportions:")
    print(train_df["target_lane_change_3s"].value_counts(normalize=True))

    print("\nTesting Classification Target Proportions:")
    print(test_df["target_lane_change_3s"].value_counts(normalize=True))

    # Establish grouped cross-validation
    print("\nCreating grouped cross-validation splits...")

    cv_splits = create_cross_validation_splits(train_df)

    for i, (train_indices, validation_indices) in enumerate(cv_splits):
        fold_train = train_df.iloc[train_indices]
        fold_validation = train_df.iloc[validation_indices]

        fold_train_vehicles = set(fold_train["Vehicle_ID"])
        fold_validation_vehicles = set(fold_validation["Vehicle_ID"])

        overlap = fold_train_vehicles.intersection(
            fold_validation_vehicles
        )

        print(f"\nFold {i + 1}:")
        print("Training observations:", len(fold_train))
        print("Validation observations:", len(fold_validation))
        print("Training vehicles:", len(fold_train_vehicles))
        print("Validation vehicles:", len(fold_validation_vehicles))
        print("Overlapping vehicles:", len(overlap))
        print("Validation positive targets:",
              fold_validation["target_lane_change_3s"].sum())

        assert len(overlap) == 0

    print("\nDataset preparation completed successfully.")

if __name__ == "__main__":
    main()