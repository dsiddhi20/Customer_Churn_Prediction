import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
import pickle
import os

# Create folders
os.makedirs("processed", exist_ok=True)

# Load dataset
df = pd.read_csv("data/churn.csv")

print("Original Dataset Shape:", df.shape)

# -----------------------------
# Encode target variable
# -----------------------------
df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

# -----------------------------
# Encode categorical features
# -----------------------------
categorical_cols = df.select_dtypes(include=["object"]).columns

label_encoders = {}

for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le

# -----------------------------
# Split features and target
# -----------------------------
X = df.drop("Churn", axis=1)
y = df["Churn"]

# -----------------------------
# Train-test split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# -----------------------------
# Feature scaling
# -----------------------------
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# -----------------------------
# Save processed data
# -----------------------------
pd.DataFrame(X_train_scaled).to_csv("processed/X_train.csv", index=False)
pd.DataFrame(X_test_scaled).to_csv("processed/X_test.csv", index=False)
y_train.to_csv("processed/y_train.csv", index=False)
y_test.to_csv("processed/y_test.csv", index=False)

# Save encoders and scaler
with open("processed/label_encoders.pkl", "wb") as f:
    pickle.dump(label_encoders, f)

with open("processed/scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

print("Preprocessing completed successfully!")
print("Processed files saved in 'processed/' folder")
