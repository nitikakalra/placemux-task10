import os
import pandas as pd


REQUIRED_COLUMNS = [
    "Pclass",
    "Sex",
    "Age",
    "Fare",
    "Embarked",
    "Survived"
]


def load_data(filepath):
    """
    Load Titanic dataset with validation.
    """

    # Check if file exists
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"Dataset not found: {filepath}"
        )

    # Read dataset
    df = pd.read_csv(filepath)

    # Empty dataset
    if df.empty:
        raise ValueError("Dataset is empty.")

    # Missing target
    if "Survived" not in df.columns:
        raise ValueError(
            "'Survived' column not found."
        )

    # Missing required columns
    missing = [
        col
        for col in REQUIRED_COLUMNS
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    print("=" * 50)
    print("Dataset Loaded Successfully")
    print("=" * 50)

    print(f"Rows    : {df.shape[0]}")
    print(f"Columns : {df.shape[1]}")

    print("\nFirst 5 Rows\n")
    print(df.head())

    return df