import joblib
import pandas as pd 


from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression 
from sklearn.metrics import r2_score, mean_absolute_error

# Load dataset
df = pd.read_csv("data/Salary_Data.csv")

# Remove missing values
df = df.dropna()

# Standardize Education Level
df["Education Level"] = df["Education Level"].replace({
    "Bachelor's Degree": "Bachelor's",
    "Master's Degree": "Master's",
    "phD": "PhD"
})

# Features
X = df[
    [
        "Age",
        "Gender",
        "Education Level",
        "Job Title",
        "Years of Experience"
    ]
]

# Target
y = df["Salary"]

# Convert text columns to numbers
X = pd.get_dummies(X)

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Training Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)

# Train model
model = LinearRegression()

model.fit(X_train, y_train) 
# Make predictions
y_pred = model.predict(X_test)

# Calculate metrics
r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)

print("\nModel Training Complete!")

print(f"\nR2 Score: {r2:.4f}")
print(f"Mean Absolute Error: {mae:.2f}")
# -------------------------
# Random Forest Model
# -------------------------

rf_model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

rf_model.fit(X_train, y_train)

rf_pred = rf_model.predict(X_test)

rf_r2 = r2_score(y_test, rf_pred)
rf_mae = mean_absolute_error(y_test, rf_pred)

print("\n===== Random Forest Results =====")
print(f"R2 Score: {rf_r2:.4f}")
print(f"Mean Absolute Error: {rf_mae:.2f}")

print("\nModel Training Complete!")

# Save the trained Random Forest model
joblib.dump(rf_model, "models/salary_model.pkl")
joblib.dump(X.columns.tolist(), "models/feature_columns.pkl")

print("Feature columns saved successfully!")

print("\nModel saved successfully!")
