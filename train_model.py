# train_model.py
import joblib
from flaml import AutoML
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from utils import load_and_prepare_scaling_data
import os
import numpy as np

print("🚀 Loading data...")
X, y, label_encoder = load_and_prepare_scaling_data("data/VM_Usage_data.csv")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

automl = AutoML()

automl.fit(
    X_train=X_train,
    y_train=y_train,
    task="classification",
    metric="accuracy",
    time_budget=300,
    ensemble=True
)

os.makedirs("models", exist_ok=True)

joblib.dump(
    {
        "model": automl,
        "label_encoder": label_encoder,
        "features": X.columns.tolist()
    },
    "models/scaling_model.pkl"
)

print("✅ Model saved at models/scaling_model.pkl")
