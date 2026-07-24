"""
K3: Training model untuk MLflow Project (dipanggil via `mlflow run`).
mlflow run sudah membuat run aktif, jadi TIDAK memanggil start_run() sendiri.
"""
import pandas as pd
import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

mlflow.sklearn.autolog()

train = pd.read_csv("diabetes_preprocessing/diabetes_train.csv")
test = pd.read_csv("diabetes_preprocessing/diabetes_test.csv")

X_train = train.drop(columns=["Outcome"]); y_train = train["Outcome"]
X_test = test.drop(columns=["Outcome"]);   y_test = test["Outcome"]

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

acc = accuracy_score(y_test, model.predict(X_test))
mlflow.log_metric("test_accuracy", acc)
print(f"Test accuracy: {acc:.4f}")
