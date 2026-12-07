
from pathlib import Path
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

# --------------------------------------------------
# 1. Load dataset
# --------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "student_marks_prediction_dataset.csv"

if not DATASET_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATASET_PATH}\n"
        "Place student_marks_prediction_dataset.csv in the same folder as this script."
    )

df = pd.read_csv(DATASET_PATH)

# --------------------------------------------------
# 2. Select input features (X) and target (y)
# --------------------------------------------------
target_column = "Final_Marks"

if target_column not in df.columns:
    raise ValueError(f"Target column '{target_column}' is missing from the CSV.")

# Student_ID is an identifier, so it is not used as a feature.
X = df.drop(columns=["Student_ID", target_column], errors="ignore")
y = df[target_column]

# Convert columns to numeric and handle missing values.
X = X.apply(pd.to_numeric, errors="coerce")
y = pd.to_numeric(y, errors="coerce")

valid_rows = y.notna()
X = X.loc[valid_rows]
y = y.loc[valid_rows]

# Fill missing feature values with each column's median.
X = X.fillna(X.median())

# --------------------------------------------------
# 3. Split data into training and testing sets
# --------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# --------------------------------------------------
# 4. Train Linear Regression model
# --------------------------------------------------
model = LinearRegression()
model.fit(X_train, y_train)

# --------------------------------------------------
# 5. Predict marks for test data
# --------------------------------------------------
y_pred = model.predict(X_test)

# Marks are expected to be between 0 and 100.
y_pred_clipped = np.clip(y_pred, 0, 100)

# --------------------------------------------------
# 6. Evaluate model performance
# --------------------------------------------------
mae = mean_absolute_error(y_test, y_pred_clipped)
mse = mean_squared_error(y_test, y_pred_clipped)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred_clipped)

# Mean Absolute Percentage Error (guard against zero actual marks).
nonzero_mask = y_test.to_numpy() != 0
if np.any(nonzero_mask):
    mape = np.mean(
        np.abs(
            (y_test.to_numpy()[nonzero_mask]
             - y_pred_clipped[nonzero_mask])
            / y_test.to_numpy()[nonzero_mask]
        )
    ) * 100
else:
    mape = float("nan")

print("\n========== LINEAR REGRESSION PERFORMANCE ==========")
print(f"Number of students       : {len(df)}")
print(f"Training samples         : {len(X_train)}")
print(f"Testing samples          : {len(X_test)}")
print(f"Mean Absolute Error      : {mae:.2f}")
print(f"Mean Squared Error       : {mse:.2f}")
print(f"Root Mean Squared Error  : {rmse:.2f}")
print(f"R-squared (R2)           : {r2:.4f}")
print(f"R-squared percentage     : {r2 * 100:.2f}%")
print(f"MAPE                     : {mape:.2f}%")

print("\n========== MODEL COEFFICIENTS ==========")
for feature, coefficient in zip(X.columns, model.coef_):
    print(f"{feature:40s}: {coefficient:.4f}")
print(f"{'Intercept':40s}: {model.intercept_:.4f}")

# --------------------------------------------------
# 7. Show actual vs predicted marks
# --------------------------------------------------
results = pd.DataFrame({
    "Actual_Marks": y_test.to_numpy(),
    "Predicted_Marks": np.round(y_pred_clipped, 2),
})
results["Prediction_Error"] = (
    results["Actual_Marks"] - results["Predicted_Marks"]
)

print("\n========== ACTUAL VS PREDICTED MARKS ==========")
print(results.head(15).to_string(index=False))

# Save predictions to a CSV file.
output_path = BASE_DIR / "linear_regression_predictions.csv"
results.to_csv(output_path, index=False)
print(f"\nPredictions saved to: {output_path}")

# --------------------------------------------------
# 8. Predict marks for a new student (example)
# --------------------------------------------------
# Values are in the same order as the input feature columns.
new_student = pd.DataFrame([{
    "Study_Hours_Per_Day": 5.0,
    "Attendance_Percentage": 85,
    "Previous_Exam_Marks": 70,
    "Assignment_Completion_Percentage": 90,
    "Sleep_Hours_Per_Day": 7.0,
    "Extracurricular_Hours_Per_Week": 2.0,
}])[X.columns]

new_prediction = model.predict(new_student)[0]
new_prediction = float(np.clip(new_prediction, 0, 100))

print("\n========== NEW STUDENT PREDICTION ==========")
print(f"Predicted Final Marks: {new_prediction:.2f} / 100")
