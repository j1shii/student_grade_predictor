import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

# Load the dataset
data = pd.read_csv("students.csv")
print("Dataset preview:")
print(data.head())

# Features (X) and target (y)
X = data[["study_hours", "attendance", "previous_score"]]
y = data["grade"]

# Split into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train the model
model = LinearRegression()
model.fit(X_train, y_train)

# Make predictions
predictions = model.predict(X_test)

# Evaluate
mae = mean_absolute_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

print("\nModel Performance:")
print(f"Mean Absolute Error: {mae:.2f}")
print(f"R2 Score: {r2:.2f}")

# Try a prediction for a new student
new_student = pd.DataFrame({
    "study_hours": [5],
    "attendance": [80],
    "previous_score": [70]
})
predicted_grade = model.predict(new_student)
print(f"\nPredicted grade for new student: {predicted_grade[0]:.2f}")