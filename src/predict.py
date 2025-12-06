import pandas as pd
import joblib

# Load model
model = joblib.load("models/threat_detector_rf.pkl")

# Load test data (or any new data)
df = pd.read_csv("data/KDDTrain+Multi.csv")

# FIX: Correct label column
target_column = "class"

# Separate features
X = df.drop(target_column, axis=1)

# Make predictions
predictions = model.predict(X)
confidences = model.predict_proba(X).max(axis=1)

# Preview first 5 predictions
for i in range(5):
    print(f"Prediction: {predictions[i]}, Confidence: {confidences[i]:.2f}")
