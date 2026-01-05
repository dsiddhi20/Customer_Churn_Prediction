import os
import pandas as pd

os.makedirs("data", exist_ok=True)

data = {
    "gender": [
        "Female","Male","Male","Female","Male","Female","Male","Female","Male","Female"
    ],
    "SeniorCitizen": [
        0,0,1,0,1,0,0,1,0,0
    ],
    "Partner": [
        "Yes","No","No","Yes","No","Yes","No","Yes","No","Yes"
    ],
    "Dependents": [
        "No","No","No","Yes","No","Yes","No","Yes","No","Yes"
    ],
    "tenure": [
        1,24,12,48,6,36,18,60,3,42
    ],
    "PhoneService": [
        "No","Yes","Yes","Yes","Yes","Yes","No","Yes","Yes","Yes"
    ],
    "InternetService": [
        "DSL","DSL","Fiber optic","DSL","Fiber optic","DSL",
        "DSL","Fiber optic","Fiber optic","DSL"
    ],
    "Contract": [
        "Month-to-month","One year","Month-to-month","Two year",
        "Month-to-month","Two year","One year","Two year",
        "Month-to-month","One year"
    ],
    "MonthlyCharges": [
        29.85,56.95,89.10,45.20,78.30,60.50,40.25,95.75,70.60,55.10
    ],
    "TotalCharges": [
        29.85,1366.8,1069.2,2169.6,469.8,2178.0,724.5,5745.0,211.8,2314.2
    ],
    "Churn": [
        "Yes","No","Yes","No","Yes","No","No","No","Yes","No"
    ]
}

df = pd.DataFrame(data)

df.to_csv("data/churn.csv", index=False)

print("Dataset created successfully!")
print("File saved at: data/churn.csv")
print("\nPreview:\n")
print(df.head())
