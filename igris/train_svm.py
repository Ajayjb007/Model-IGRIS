# Step 1: Import required libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report
import joblib
import os

# Step 2: Load dataset from CSV
DATA_FILE = "typing_data.csv"   # Flask will save login data here

if not os.path.exists(DATA_FILE):
    raise FileNotFoundError(f"{DATA_FILE} not found! Please run Flask app to collect data first.")

df = pd.read_csv(DATA_FILE)

# Step 3: Features (X) and labels (y)
X = df.drop(columns=["label"])   # features: reaction_time, accuracy_rate, decision_consistency
y = df["label"]                  # labels: user (1) or intruder (0)

# Step 4: Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# Step 5: Build pipeline
model = Pipeline([
    ("scaler", StandardScaler()),
    ("svm", SVC(kernel="rbf", probability=True))
])

# Step 6: Train model
model.fit(X_train, y_train)

# Step 7: Evaluate
y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Report:\n", classification_report(y_test, y_pred))

# Step 8: Save model
joblib.dump(model, "svm_auth_pipeline.joblib")
print("Model saved as svm_auth_pipeline.joblib")
