import pandas as pd
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("data/churn.csv")

print("First 5 rows of dataset:\n")
print(df.head())

print("\nDataset Information:\n")
print(df.info())

print("\nStatistical Summary:\n")
print(df.describe())

print("\nChurn Distribution:\n")
print(df["Churn"].value_counts())

# -----------------------------
# Churn Count Plot
# -----------------------------
plt.figure()
df["Churn"].value_counts().plot(kind="bar")
plt.title("Churn Distribution")
plt.xlabel("Churn")
plt.ylabel("Count")
plt.show()

# -----------------------------
# Gender vs Churn
# -----------------------------
plt.figure()
pd.crosstab(df["gender"], df["Churn"]).plot(kind="bar")
plt.title("Gender vs Churn")
plt.xlabel("Gender")
plt.ylabel("Count")
plt.show()

# -----------------------------
# Contract vs Churn
# -----------------------------
plt.figure()
pd.crosstab(df["Contract"], df["Churn"]).plot(kind="bar")
plt.title("Contract Type vs Churn")
plt.xlabel("Contract Type")
plt.ylabel("Count")
plt.show()

# -----------------------------
# Tenure vs Churn
# -----------------------------
plt.figure()
df[df["Churn"] == "Yes"]["tenure"].plot(kind="hist", alpha=0.7, label="Churn = Yes")
df[df["Churn"] == "No"]["tenure"].plot(kind="hist", alpha=0.7, label="Churn = No")
plt.legend()
plt.title("Tenure Distribution by Churn")
plt.xlabel("Tenure (Months)")
plt.ylabel("Frequency")
plt.show()

# -----------------------------
# Monthly Charges vs Churn
# -----------------------------
plt.figure()
df.boxplot(column="MonthlyCharges", by="Churn")
plt.title("Monthly Charges vs Churn")
plt.suptitle("")
plt.xlabel("Churn")
plt.ylabel("Monthly Charges")
plt.show()
