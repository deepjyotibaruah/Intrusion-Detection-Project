import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

print("Loading Dataset...")

columns = [
    "duration","protocol_type","service","flag","src_bytes","dst_bytes",
    "land","wrong_fragment","urgent","hot","num_failed_logins",
    "logged_in","num_compromised","root_shell","su_attempted",
    "num_root","num_file_creations","num_shells","num_access_files",
    "num_outbound_cmds","is_host_login","is_guest_login",
    "count","srv_count","serror_rate","srv_serror_rate",
    "rerror_rate","srv_rerror_rate","same_srv_rate",
    "diff_srv_rate","srv_diff_host_rate","dst_host_count",
    "dst_host_srv_count","dst_host_same_srv_rate",
    "dst_host_diff_srv_rate","dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate","dst_host_serror_rate",
    "dst_host_srv_serror_rate","dst_host_rerror_rate",
    "dst_host_srv_rerror_rate","label"
]

data = pd.read_csv("KDDTrain.txt", names=columns)

print("Dataset Loaded Successfully!")
print("Total Records:", len(data))

# Convert label to binary
data["label"] = data["label"].apply(lambda x: 0 if x == "normal" else 1)

# 🔥 IMPORTANT FIX:
# Convert all categorical columns using get_dummies
data = pd.get_dummies(data)

# Separate features and target
X = data.drop("label", axis=1)
y = data["label"]

# Scale data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("Training Isolation Forest Model...")

model = IsolationForest(contamination=0.1, random_state=42)
model.fit(X_scaled)

predictions = model.predict(X_scaled)
predictions = np.where(predictions == -1, 1, 0)

print("\nModel Evaluation:\n")

accuracy = accuracy_score(y, predictions)
print("Accuracy:", round(accuracy * 100, 2), "%")

print("\nConfusion Matrix:")
print(confusion_matrix(y, predictions))

print("\nClassification Report:")
print(classification_report(y, predictions))