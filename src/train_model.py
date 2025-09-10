import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
import joblib

# ------------------------
# LOAD DATA
# ------------------------
df = pd.read_csv("../data/transactions.csv")

# We will use only numeric features for anomaly detection
features = df[["Amount", "CustomerID"]]

# ------------------------
# TRAIN MODEL
# ------------------------
model = IsolationForest(n_estimators=100, contamination=0.02, random_state=42)
model.fit(features)

# Predict anomalies (-1 = anomaly, 1 = normal)
df["Anomaly_Pred"] = model.predict(features)
df["Risk_Score"] = model.decision_function(features) * -1  # higher = riskier

# Convert prediction values: -1 → 1 (fraud), 1 → 0 (normal)
df["Anomaly_Pred"] = df["Anomaly_Pred"].apply(lambda x: 1 if x == -1 else 0)

# ------------------------
# SAVE OUTPUT & MODEL
# ------------------------
df.to_csv("../data/transactions_scored.csv", index=False)
joblib.dump(model, "../model/anomaly_model.pkl")

print("✅ Model trained and saved as anomaly_model.pkl")
print("✅ Scored transactions saved in transactions_scored.csv")
