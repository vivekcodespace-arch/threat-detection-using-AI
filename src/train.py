import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import joblib

# Load preprocessed data
df = pd.read_csv("data/KDDTrain+Multi.csv")

# FIX: Use the correct label column
target_column = "class"

# Separate features and target
X = df.drop(target_column, axis=1)
y = df[target_column]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train Random Forest model
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)

# Evaluate model
accuracy = rf_model.score(X_test, y_test)
print(f"Model Training Complete! Accuracy: {accuracy:.4f}")

# Save model
joblib.dump(rf_model, "models/threat_detector_rf.pkl")
print("Model saved to models/threat_detector_rf.pkl")
