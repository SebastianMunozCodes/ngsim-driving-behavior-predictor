from pathlib import Path

from src.data_loader import load_data
from src.preprocessing import preprocess_data

def main():
    project_root = Path(__file__).resolve().parent

    raw_data_path = project_root / "data" / "raw" / "ngsim_us101.csv"
    processed_data_path = (project_root / "data" / "processed" / "ngsim_us101_cleaned.csv")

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

if __name__ == "__main__":
    main()