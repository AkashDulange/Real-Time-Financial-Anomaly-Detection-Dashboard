import pandas as pd
import joblib

# ------------------------
# LOAD MODEL
# ------------------------
model = joblib.load("../model/anomaly_model.pkl")

# ------------------------
# LOAD NEW TRANSACTIONS
# ------------------------
# Example: new_transactions.csv should be placed in data/ folder
df_new = pd.read_csv("../data/new_transactions.csv")

# Use only numeric features (same as training)
features = df_new[["Amount", "CustomerID"]]

# ------------------------
# PREDICT ANOMALIES
# ------------------------
df_new["Anomaly_Pred"] = model.predict(features)
df_new["Risk_Score"] = model.decision_function(features) * -1

# Convert -1 → 1 (fraud), 1 → 0 (normal)
df_new["Anomaly_Pred"] = df_new["Anomaly_Pred"].apply(lambda x: 1 if x == -1 else 0)

# ------------------------
# SAVE RESULTS
# ------------------------
df_new.to_csv("../data/new_transactions_scored.csv", index=False)

print("✅ Predictions saved to new_transactions_scored.csv")
