import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib
import numpy as np

# ------------------------
# Load Dataset
# ------------------------
df = pd.read_csv("../data/raw/cloud_traffic.csv")  # regenerated data

# Drop attack_type column
df = df.drop("attack_type", axis=1)

# Encode protocol
df["protocol"] = df["protocol"].map({"TCP": 1, "UDP": 0})

# ------------------------
# Separate Features and Labels
# ------------------------
features = df.drop(["label","time_index"], axis=1)
labels = df["label"]

# ------------------------
# Random Forest Split (Stratified)
# ------------------------
X_train, X_test, y_train, y_test = train_test_split(
    features,
    labels,
    test_size=0.2,
    random_state=42,
    stratify=labels
)

# Save unscaled CSVs for Random Forest
X_train.to_csv("../data/processed/X_train.csv", index=False)
X_test.to_csv("../data/processed/X_test.csv", index=False)
y_train.to_csv("../data/processed/y_train.csv", index=False)
y_test.to_csv("../data/processed/y_test.csv", index=False)

# ------------------------
# Scaling for LSTM
# ------------------------
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Save scaled CSVs for LSTM
pd.DataFrame(X_train_scaled, columns=X_train.columns).to_csv("../data/processed/X_train_scaled.csv", index=False)
pd.DataFrame(X_test_scaled, columns=X_test.columns).to_csv("../data/processed/X_test_scaled.csv", index=False)

# Save scaler
joblib.dump(scaler, "../data/processed/scaler.pkl")

# ------------------------
# Time-Based Split for LSTM Sequences
# ------------------------
split_index = int(len(df) * 0.8)
X_train_seq_base = pd.DataFrame(scaler.transform(features.iloc[:split_index]))
X_test_seq_base = pd.DataFrame(scaler.transform(features.iloc[split_index:]))
y_train_seq_base = labels.iloc[:split_index].reset_index(drop=True)
y_test_seq_base = labels.iloc[split_index:].reset_index(drop=True)

# ------------------------
# Create sequences for LSTM
# ------------------------
SEQUENCE_LENGTH = 10

def create_sequences(X, y, seq_length):
    X_seq = []
    y_seq = []
    for i in range(len(X) - seq_length):
        X_seq.append(X.iloc[i:i+seq_length].values)
        y_seq.append(y.iloc[i+seq_length])
    return np.array(X_seq), np.array(y_seq)

X_train_seq, y_train_seq = create_sequences(X_train_seq_base, y_train_seq_base, SEQUENCE_LENGTH)
X_test_seq, y_test_seq = create_sequences(X_test_seq_base, y_test_seq_base, SEQUENCE_LENGTH)

# Save sequences for LSTM
np.save("../data/processed/X_train_seq.npy", X_train_seq)
np.save("../data/processed/y_train_seq.npy", y_train_seq)
np.save("../data/processed/X_test_seq.npy", X_test_seq)
np.save("../data/processed/y_test_seq.npy", y_test_seq)

print("✅ Preprocessing completed for both Random Forest and LSTM!")
print(f"Random Forest train/test sizes: {X_train.shape[0]}/{X_test.shape[0]}")
print(f"LSTM sequence train/test sizes: {X_train_seq.shape[0]}/{X_test_seq.shape[0]}")