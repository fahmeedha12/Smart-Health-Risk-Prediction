import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score

# Load Dataset
data = pd.read_csv("data/diabetes_prediction_dataset.csv")

# Convert Categorical Columns
label_encoder = LabelEncoder()

data["gender"] = label_encoder.fit_transform(data["gender"])
data["smoking_history"] = label_encoder.fit_transform(data["smoking_history"])

# Features and Target
X = data.drop("diabetes", axis=1)
y = data["diabetes"]

# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Train Model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)

print(f"Model Accuracy: {accuracy * 100:.2f}%")

# Save Model
joblib.dump(model, "models/health_model.pkl")

print("✅ Model trained successfully!")
print("✅ Model saved as models/health_model.pkl")