import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta

# ------------------------
# CONFIGURATION
# ------------------------
NUM_TRANSACTIONS = 10000   # total number of transactions to generate
FRAUD_RATIO = 0.02         # 2% fraud transactions

# ------------------------
# FUNCTION TO GENERATE RANDOM DATA
# ------------------------
def generate_transactions(num_transactions=NUM_TRANSACTIONS, fraud_ratio=FRAUD_RATIO):
    transaction_ids = range(1, num_transactions + 1)

    # Generate random transaction amounts
    amounts = np.random.exponential(scale=200, size=num_transactions).round(2)

    # Random customer IDs
    customer_ids = np.random.randint(1000, 2000, size=num_transactions)

    # Transaction types
    transaction_types = np.random.choice(
        ["Online Purchase", "POS Purchase", "ATM Withdrawal", "Funds Transfer"],
        size=num_transactions
    )

    # Locations (simplified)
    locations = np.random.choice(
        ["New York", "London", "Paris", "Tokyo", "Delhi", "Singapore"],
        size=num_transactions
    )

    # Generate timestamps
    start_date = datetime(2023, 1, 1)
    timestamps = [start_date + timedelta(minutes=random.randint(0, 365*24*60)) for _ in range(num_transactions)]

    # Mark anomalies (fraud)
    is_fraud = np.zeros(num_transactions)
    fraud_indices = np.random.choice(num_transactions, int(num_transactions * fraud_ratio), replace=False)
    is_fraud[fraud_indices] = 1

    # Assemble DataFrame
    df = pd.DataFrame({
        "TransactionID": transaction_ids,
        "CustomerID": customer_ids,
        "Amount": amounts,
        "TransactionType": transaction_types,
        "Location": locations,
        "Timestamp": timestamps,
        "Is_Fraud": is_fraud
    })

    return df

# ------------------------
# MAIN SCRIPT
# ------------------------
if __name__ == "__main__":
    df = generate_transactions()
    df.to_csv("../data/transactions.csv", index=False)
    print("✅ transactions.csv file generated in /data folder with", len(df), "records.")
