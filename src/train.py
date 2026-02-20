import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import joblib
import os

X_train = pd.read_csv("data/processed/X_train.csv")
X_test = pd.read_csv("data/processed/X_test.csv")
y_train = pd.read_csv("data/processed/y_train.csv")
y_test = pd.read_csv("data/processed/y_test.csv")

model = LogisticRegression()
model.fit(X_train, y_train.values.ravel())

predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)

os.makedirs("models", exist_ok=True)
joblib.dump(model, "models/model.pkl")

print(f"Model trained successfully.")
print(f"Accuracy: {accuracy:.2f}")