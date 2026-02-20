import pandas as pd
from sklearn.metrics import accuracy_score
import joblib

X_test = pd.read_csv("data/processed/X_test.csv")
y_test = pd.read_csv("data/processed/y_test.csv")

model = joblib.load("models/model.pkl")

predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)

print(f"Final Accuracy: {accuracy:.2f}")