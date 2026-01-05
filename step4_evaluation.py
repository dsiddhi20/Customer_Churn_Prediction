import pandas as pd
import pickle
import os
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_auc_score,
    roc_curve
)

# Create results folder
os.makedirs("results", exist_ok=True)

# Load processed data
X_test = pd.read_csv("processed/X_test.csv")
y_test = pd.read_csv("processed/y_test.csv").values.ravel()

# Load model (auto-detect model file)
model_file = None
for file in os.listdir("models"):
    if file.endswith(".pkl"):
        model_file = os.path.join("models", file)
        break

if model_file is None:
    raise FileNotFoundError("No trained model found in models/ folder")

with open(model_file, "rb") as f:
    model = pickle.load(f)

print("Loaded model:", model_file)

# -----------------------------
# Predictions
# -----------------------------
y_pred = model.predict(X_test)

# -----------------------------
# Accuracy
# -----------------------------
acc = accuracy_score(y_test, y_pred)
print("Accuracy:", acc)

with open("results/accuracy.txt", "w") as f:
    f.write(f"Accuracy: {acc:.4f}")

# -----------------------------
# Classification Report
# -----------------------------
report = classification_report(y_test, y_pred)

print("\nClassification Report:\n", report)

with open("results/classification_report.txt", "w") as f:
    f.write(report)

# -----------------------------
# Confusion Matrix
# -----------------------------
cm = confusion_matrix(y_test, y_pred)

disp = ConfusionMatrixDisplay(confusion_matrix=cm)
disp.plot()
plt.title("Confusion Matrix")
plt.savefig("results/confusion_matrix.png")
plt.close()

# -----------------------------
# ROC-AUC Curve
# -----------------------------
if hasattr(model, "predict_proba"):
    y_prob = model.predict_proba(X_test)[:, 1]
else:
    y_prob = model.decision_function(X_test)

roc_auc = roc_auc_score(y_test, y_prob)

fpr, tpr, _ = roc_curve(y_test, y_prob)

plt.figure()
plt.plot(fpr, tpr, label=f"ROC-AUC = {roc_auc:.2f}")
plt.plot([0, 1], [0, 1], linestyle="--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.savefig("results/roc_curve.png")
plt.close()

with open("results/roc_auc.txt", "w") as f:
    f.write(f"ROC-AUC Score: {roc_auc:.4f}")

print("Evaluation completed. Results saved in 'results/' folder.")
