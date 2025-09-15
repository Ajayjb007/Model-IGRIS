import joblib

# Step 1: Load the saved model
model = joblib.load("svm_auth_pipeline.joblib")
print("Model loaded successfully!")

# Step 2: Example test values (new login attempt)
# reaction_time, accuracy_rate, decision_consistency
new_sample = [[910,0.50,0.42]]

# Step 3: Predict
prediction = model.predict(new_sample)
probability = model.predict_proba(new_sample)

# Step 4: Show result
if prediction[0] == 0:
    print("Result: ✅ User detected")
else:
    print("Result: ❌ Intruder detected")

print("Probabilities (Intruder, User):", probability)
