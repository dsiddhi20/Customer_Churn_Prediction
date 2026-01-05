import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import pickle
import os

# Load processed data
X_train = pd.read_csv("processed/X_train.csv")
X_test = pd.read_csv("processed/X_test.csv")
y_train = pd.read_csv("processed/y_train.csv").values.ravel()
y_test = pd.read_csv("processed/y_test.csv").values.ravel()

# -----------------------------
# Logistic Regression
# -----------------------------
lr_model = LogisticRegression(max_iter=1000)
lr_model.fit(X_train, y_train)

lr_pred = lr_model.predict(X_test)
lr_acc = accuracy_score(y_test, lr_pred)

print("Logistic Regression Accuracy:", lr_acc)

# -----------------------------
# Random Forest
# -----------------------------
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)

rf_pred = rf_model.predict(X_test)
rf_acc = accuracy_score(y_test, rf_pred)

print("Random Forest Accuracy:", rf_acc)

# -----------------------------
# Save best model
# -----------------------------
os.makedirs("models", exist_ok=True)

if rf_acc >= lr_acc:
    best_model = rf_model
    model_name = "random_forest.pkl"
    print("Best Model: Random Forest")
else:
    best_model = lr_model
    model_name = "logistic_regression.pkl"
    print("Best Model: Logistic Regression")

with open(f"models/{model_name}", "wb") as f:
    pickle.dump(best_model, f)

print("Best model saved in 'models/' folder")
