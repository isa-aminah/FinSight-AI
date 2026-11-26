
import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta
from pathlib import Path

# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

np.random.seed(42)
random.seed(42)

TOTAL_TRANSACTIONS = 1000
ANOMALY_COUNT = 50

OUTPUT_DIR = Path("data")
OUTPUT_DIR.mkdir(exist_ok=True)

# --------------------------------------------------
# 2. SAMPLE DATA OPTIONS
# --------------------------------------------------

transaction_types = [
    "Payment", "Transfer", "Withdrawal", "Deposit"
]

merchant_categories = [
    "Grocery", "Shopping", "Restaurant",
    "Travel", "Electronics", "Healthcare",
    "Entertainment", "Fuel"
]

locations = [
    "Bengaluru", "Mumbai", "Delhi",
    "Hyderabad", "Chennai", "Pune",
    "Dubai", "London", "Singapore",
    "New York"
]

payment_methods = [
    "Credit Card", "Debit Card",
    "UPI", "Bank Transfer"
]

device_types = [
    "Mobile", "Desktop", "ATM"
]

# --------------------------------------------------
# 3. GENERATE NORMAL TRANSACTIONS
# --------------------------------------------------

transactions = []

start_date = datetime.now() - timedelta(days=90)

for i in range(TOTAL_TRANSACTIONS - ANOMALY_COUNT):

    transaction_date = start_date + timedelta(
        seconds=random.randint(
            0, 90 * 24 * 60 * 60
        )
    )

    transaction_type = random.choice(transaction_types)

    amount = round(
        np.random.lognormal(mean=6.0, sigma=0.8), 2
    )

    transactions.append({
        "transaction_id": f"TXN{i + 1:05d}",
        "customer_id": f"CUST{random.randint(1001, 1200)}",
        "transaction_date": transaction_date,
        "amount": amount,
        "transaction_type": transaction_type,
        "merchant_category": random.choice(merchant_categories),
        "location": random.choice(locations[:6]),
        "payment_method": random.choice(payment_methods),
        "device_type": random.choice(device_types),
        "is_international": 0,
        "account_age_days": random.randint(180, 3000),
        "hour": random.randint(7, 22),
        "true_label": 0
    })

# --------------------------------------------------
# 4. GENERATE UNUSUAL TRANSACTIONS
# --------------------------------------------------

for i in range(ANOMALY_COUNT):

    transaction_date = start_date + timedelta(
        seconds=random.randint(
            0, 90 * 24 * 60 * 60
        )
    )

    pattern = i % 5

    amount = round(
        np.random.lognormal(mean=6.0, sigma=0.8), 2
    )

    location = random.choice(locations[:6])
    is_international = 0
    account_age = random.randint(180, 3000)
    hour = random.randint(7, 22)

    # Pattern 1: Unusually large transaction
    if pattern == 0:
        amount = round(random.uniform(50000, 150000), 2)

    # Pattern 2: International transaction
    elif pattern == 1:
        location = random.choice(locations[6:])
        is_international = 1
        amount = round(random.uniform(10000, 80000), 2)

    # Pattern 3: New account with high transaction
    elif pattern == 2:
        account_age = random.randint(1, 15)
        amount = round(random.uniform(15000, 60000), 2)

    # Pattern 4: Unusual transaction time
    elif pattern == 3:
        hour = random.choice([0, 1, 2, 3, 4])
        amount = round(random.uniform(10000, 40000), 2)

    # Pattern 5: Combination of unusual characteristics
    elif pattern == 4:
        location = random.choice(locations[6:])
        is_international = 1
        account_age = random.randint(1, 30)
        hour = random.choice([0, 1, 2, 3, 4])
        amount = round(random.uniform(70000, 150000), 2)

    transactions.append({
        "transaction_id": f"TXN{TOTAL_TRANSACTIONS - ANOMALY_COUNT + i + 1:05d}",
        "customer_id": f"CUST{random.randint(1001, 1200)}",
        "transaction_date": transaction_date,
        "amount": amount,
        "transaction_type": random.choice(transaction_types),
        "merchant_category": random.choice(merchant_categories),
        "location": location,
        "payment_method": random.choice(payment_methods),
        "device_type": random.choice(device_types),
        "is_international": is_international,
        "account_age_days": account_age,
        "hour": hour,
        "true_label": 1
    })

# --------------------------------------------------
# 5. CREATE DATAFRAME
# --------------------------------------------------

df = pd.DataFrame(transactions)

# Shuffle records so anomalies are not grouped together
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

# --------------------------------------------------
# 6. SAVE DATASET
# --------------------------------------------------

output_file = OUTPUT_DIR / "transactions.csv"

df.to_csv(output_file, index=False)

# --------------------------------------------------
# 7. DISPLAY DATASET INFORMATION
# --------------------------------------------------

print("\n======================================")
print("       FINSIGHT AI DATA GENERATOR")
print("======================================")

print(f"\nTotal transactions: {len(df)}")

print(f"Normal transactions: {(df['true_label'] == 0).sum()}")

print(f"Unusual transactions: {(df['true_label'] == 1).sum()}")

print(f"\nDataset saved to: {output_file}")

print("\nDataset preview:")
print(df.head(10).to_string(index=False))

print("\nDataset information:")
print(df.info())

print("\nDataset statistics:")
print(df['amount'].describe())

print("\n======================================")
print("       DATA GENERATION COMPLETE")
print("======================================")
