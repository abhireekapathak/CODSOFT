import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


df = pd.read_csv("data/Churn_Modelling.csv")

df = df.drop(["RowNumber", "CustomerId", "Surname"], axis=1)

df = pd.get_dummies(df, columns=["Geography", "Gender"], drop_first=True)

X = df.drop("Exited", axis=1)
y = df["Exited"]

feature_columns = X.columns.tolist()
joblib.dump(feature_columns, "feature_columns.pkl")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train_scaled, y_train)

y_pred = model.predict(X_test_scaled)

accuracy = accuracy_score(y_test, y_pred)
report = classification_report(y_test, y_pred, target_names=["Not Churned", "Churned"])
matrix = confusion_matrix(y_test, y_pred)

print("\nCustomer Churn Prediction Model Evaluation")
print("------------------------------------------")
print(f"Accuracy: {accuracy:.4f}")

print("\nClassification Report:")
print(report)

print("\nConfusion Matrix:")
print(matrix)

joblib.dump(model, "model.pkl")
joblib.dump(scaler, "scaler.pkl")

print("\nModel saved as model.pkl")
print("Scaler saved as scaler.pkl")
print("Feature columns saved as feature_columns.pkl")