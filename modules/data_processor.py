
import pandas as pd
import numpy as np
from pathlib import Path


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

DATA_PATH = Path("data/transactions.csv")
PROCESSED_PATH = Path("data/processed_transactions.csv")


# --------------------------------------------------
# 2. LOAD DATASET
# --------------------------------------------------

def load_data():

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    print("\n========== DATA LOADING ==========")
    print("Dataset loaded successfully!")
    print("Rows:", len(df))
    print("Columns:", len(df.columns))

    return df


# --------------------------------------------------
# 3. DATA QUALITY CHECK
# --------------------------------------------------

def check_data_quality(df):

    print("\n========== DATA QUALITY ==========")

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nDuplicate transaction IDs:")
    print(df["transaction_id"].duplicated().sum())

    print("\nDuplicate records:")
    print(df.duplicated().sum())

    print("\nData types:")
    print(df.dtypes)


# --------------------------------------------------
# 4. DATA CLEANING
# --------------------------------------------------

def clean_data(df):

    df = df.copy()

    # Remove duplicate transactions
    df = df.drop_duplicates(
        subset=["transaction_id"]
    )

    # Convert transaction date
    df["transaction_date"] = pd.to_datetime(
        df["transaction_date"],
        errors="coerce"
    )

    # Convert numerical columns
    numerical_columns = [
        "amount",
        "is_international",
        "account_age_days",
        "hour",
        "true_label"
    ]

    for column in numerical_columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    # Handle missing numerical values
    df["amount"] = df["amount"].fillna(
        df["amount"].median()
    )

    df["is_international"] = df[
        "is_international"
    ].fillna(0)

    df["account_age_days"] = df[
        "account_age_days"
    ].fillna(
        df["account_age_days"].median()
    )

    df["hour"] = df["hour"].fillna(12)

    df["true_label"] = df[
        "true_label"
    ].fillna(0)

    # Remove invalid transaction amounts
    df = df[df["amount"] > 0]

    # Fill missing categorical values
    categorical_columns = [
        "customer_id",
        "transaction_type",
        "merchant_category",
        "location",
        "payment_method",
        "device_type"
    ]

    for column in categorical_columns:
        df[column] = df[column].fillna("Unknown")

    # Remove records with invalid dates
    df = df.dropna(
        subset=["transaction_date"]
    )

    df = df.reset_index(drop=True)

    print("\n========== DATA CLEANING ==========")
    print("Cleaning completed!")
    print("Remaining records:", len(df))

    return df


# --------------------------------------------------
# 5. FEATURE ENGINEERING
# --------------------------------------------------

def engineer_features(df):

    df = df.copy()

    # Log transformation reduces extreme amount skew
    df["log_amount"] = np.log1p(df["amount"])

    # Extract time-related information
    df["transaction_day"] = (
        df["transaction_date"].dt.day
    )

    df["transaction_month"] = (
        df["transaction_date"].dt.month
    )

    df["day_of_week"] = (
        df["transaction_date"].dt.dayofweek
    )

    # Identify transactions during late-night hours
    df["is_night"] = (
        (df["hour"] >= 0) &
        (df["hour"] <= 5)
    ).astype(int)

    # Identify relatively new accounts
    df["is_new_account"] = (
        df["account_age_days"] <= 30
    ).astype(int)

    # Identify high-value transactions
    df["is_high_value"] = (
        df["amount"] > 50000
    ).astype(int)

    print("\n========== FEATURE ENGINEERING ==========")
    print("New features created:")
    print(
        "log_amount, transaction_day, "
        "transaction_month, day_of_week, "
        "is_night, is_new_account, is_high_value"
    )

    return df


# --------------------------------------------------
# 6. EXPLORATORY DATA ANALYSIS
# --------------------------------------------------

def perform_eda(df):

    print("\n========== EXPLORATORY DATA ANALYSIS ==========")

    print("\n1. Transaction Amount Statistics:")
    print(df["amount"].describe())

    print("\n2. Transaction Type Distribution:")
    print(df["transaction_type"].value_counts())

    print("\n3. Merchant Category Distribution:")
    print(df["merchant_category"].value_counts())

    print("\n4. Payment Method Distribution:")
    print(df["payment_method"].value_counts())

    print("\n5. Location Distribution:")
    print(df["location"].value_counts())

    print("\n6. International Transactions:")
    print(df["is_international"].value_counts())

    print("\n7. Ground-truth Label Distribution:")
    print(df["true_label"].value_counts())

    print("\n8. Average Amount by Category:")
    print(
        df.groupby("merchant_category")["amount"]
        .mean()
        .round(2)
        .sort_values(ascending=False)
    )

    print("\n9. Night-time Transactions:")
    print(df["is_night"].value_counts())


# --------------------------------------------------
# 7. SAVE PROCESSED DATASET
# --------------------------------------------------

def save_processed_data(df):

    df.to_csv(
        PROCESSED_PATH,
        index=False
    )

    print("\n========== DATA EXPORT ==========")
    print("Processed dataset saved!")
    print("File:", PROCESSED_PATH)


# --------------------------------------------------
# 8. MAIN EXECUTION
# --------------------------------------------------

def main():

    df = load_data()

    check_data_quality(df)

    df = clean_data(df)

    df = engineer_features(df)

    perform_eda(df)

    save_processed_data(df)

    print("\n====================================")
    print("FIN SIGHT AI DATA PROCESSING COMPLETE")
    print("====================================")


if __name__ == "__main__":
    main()
