# train_model.py
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM
from sklearn.pipeline import Pipeline
import joblib
import os

# Absolute paths
BASE_DIR = os.path.abspath(os.path.dirname(__file__))
DATA_FILE = os.path.join(BASE_DIR, "typing_data.csv")
MODEL_FILE = os.path.join(BASE_DIR, "ocsvm_auth_pipeline.joblib")  # renamed for clarity

def train_model():
    try:
        if not os.path.exists(DATA_FILE):
            print(f"{DATA_FILE} not found! Please collect data first.")
            return

        # Read CSV
        df = pd.read_csv(DATA_FILE)

        # Required columns
        required_columns = ["reaction_time", "accuracy_rate", "decision_consistency"]
        for col in required_columns:
            if col not in df.columns:
                raise ValueError(f"Column '{col}' missing in CSV!")

        # Drop missing values & ensure numeric
        df[required_columns] = df[required_columns].apply(pd.to_numeric, errors='coerce')
        df = df.dropna()

        if df.empty:
            print("No valid data to train on after cleaning!")
            return

        # Features
        X = df[required_columns]

        # Build pipeline: StandardScaler + One-Class SVM
        model = Pipeline([
            ("scaler", StandardScaler()),
            ("ocsvm", OneClassSVM(kernel="rbf", gamma='auto', nu=0.1))
        ])

        # Train model
        model.fit(X)
        print(f"✅ One-Class SVM trained on {len(X)} samples.")

        # Save model
        joblib.dump(model, MODEL_FILE)
        print(f"Model saved as {MODEL_FILE}")

    except Exception as e:
        print("❌ Error during model training:", e)
        raise e
