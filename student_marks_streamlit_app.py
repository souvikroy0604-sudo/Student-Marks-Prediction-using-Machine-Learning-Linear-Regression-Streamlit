"""
Streamlit App: Student Marks Prediction using Linear Regression

Required files in the same folder:
    app.py
    student_marks_prediction_dataset.csv

Install:
    pip install streamlit pandas numpy scikit-learn

Run:
    streamlit run app.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.linear_model import LinearRegression

# ---------------------------------------------------------
# Page configuration
# ---------------------------------------------------------
st.set_page_config(
    page_title="Student Marks Predictor",
    page_icon="🎓",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "student_marks_prediction_dataset.csv"

FEATURE_COLUMNS = [
    "Study_Hours_Per_Day",
    "Attendance_Percentage",
    "Previous_Exam_Marks",
    "Assignment_Completion_Percentage",
    "Sleep_Hours_Per_Day",
    "Extracurricular_Hours_Per_Week",
]
TARGET_COLUMN = "Final_Marks"


# ---------------------------------------------------------
# Train model once and reuse it during the Streamlit session
# ---------------------------------------------------------
@st.cache_resource
def train_model():
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            "Training dataset not found. Place "
            "'student_marks_prediction_dataset.csv' in the same folder as app.py."
        )

    data = pd.read_csv(DATASET_PATH)

    missing_columns = [
        column for column in FEATURE_COLUMNS + [TARGET_COLUMN]
        if column not in data.columns
    ]
    if missing_columns:
        raise ValueError(
            "The training dataset is missing these columns: "
            + ", ".join(missing_columns)
        )

    X = data[FEATURE_COLUMNS].apply(pd.to_numeric, errors="coerce")
    y = pd.to_numeric(data[TARGET_COLUMN], errors="coerce")

    valid_rows = y.notna()
    X = X.loc[valid_rows]
    y = y.loc[valid_rows]

    medians = X.median()
    X = X.fillna(medians)

    model = LinearRegression()
    model.fit(X, y)

    return model, medians


try:
    model, training_medians = train_model()
except Exception as error:
    st.error(f"Unable to load/train the model: {error}")
    st.stop()


# ---------------------------------------------------------
# Prediction helper: always restrict marks to 0 through 100
# ---------------------------------------------------------
def predict_marks(input_data):
    predictions = model.predict(input_data[FEATURE_COLUMNS])
    return np.clip(predictions, 0, 100)


# ---------------------------------------------------------
# App heading
# ---------------------------------------------------------
st.title("🎓 Student Marks Prediction System")
st.write(
    "Predict a student's final marks using a trained Linear Regression model. "
    "You can predict one student or upload a CSV file containing multiple students."
)

st.info(
    "Prediction rule: values greater than or equal to 100 are returned as 100, "
    "and values less than or equal to 0 are returned as 0."
)

# ---------------------------------------------------------
# Section 1: Individual student prediction
# ---------------------------------------------------------
st.header("1. Individual Student Prediction")
st.write("Enter the student's details below.")

with st.form("single_student_form"):
    col1, col2 = st.columns(2)

    with col1:
        study_hours = st.number_input(
            "Study Hours Per Day",
            min_value=0.0,
            max_value=24.0,
            value=5.0,
            step=0.5
        )
        attendance = st.number_input(
            "Attendance Percentage",
            min_value=0.0,
            max_value=100.0,
            value=85.0,
            step=1.0
        )
        previous_marks = st.number_input(
            "Previous Exam Marks",
            min_value=0.0,
            max_value=100.0,
            value=70.0,
            step=1.0
        )

    with col2:
        assignment = st.number_input(
            "Assignment Completion Percentage",
            min_value=0.0,
            max_value=100.0,
            value=90.0,
            step=1.0
        )
        sleep_hours = st.number_input(
            "Sleep Hours Per Day",
            min_value=0.0,
            max_value=24.0,
            value=7.0,
            step=0.5
        )
        extracurricular = st.number_input(
            "Extracurricular Hours Per Week",
            min_value=0.0,
            max_value=168.0,
            value=2.0,
            step=0.5
        )

    submitted = st.form_submit_button(
        "Predict Final Marks",
        type="primary",
        use_container_width=True
    )

if submitted:
    one_student = pd.DataFrame([{
        "Study_Hours_Per_Day": study_hours,
        "Attendance_Percentage": attendance,
        "Previous_Exam_Marks": previous_marks,
        "Assignment_Completion_Percentage": assignment,
        "Sleep_Hours_Per_Day": sleep_hours,
        "Extracurricular_Hours_Per_Week": extracurricular,
    }])

    prediction = float(predict_marks(one_student)[0])

    st.success("Prediction completed!")
    st.metric("Predicted Final Marks", f"{prediction:.2f} / 100")


st.divider()

# ---------------------------------------------------------
# Section 2: Batch prediction from uploaded CSV
# ---------------------------------------------------------
st.header("2. Bulk Student Marks Prediction")
st.write(
    "Upload a CSV file containing the six input columns listed below. "
    "The app will add a `Predicted_Final_Marks` column to the output."
)

with st.expander("Required CSV columns and format"):
    st.code(
        "Student_ID,Study_Hours_Per_Day,Attendance_Percentage,"
        "Previous_Exam_Marks,Assignment_Completion_Percentage,"
        "Sleep_Hours_Per_Day,Extracurricular_Hours_Per_Week",
        language="text"
    )
    st.caption(
        "Student_ID is optional. The six numerical feature columns are required. "
        "Do not include Final_Marks in the uploaded file."
    )

uploaded_file = st.file_uploader(
    "Upload students' CSV file",
    type=["csv"],
    key="batch_csv_uploader"
)

if uploaded_file is not None:
    try:
        uploaded_data = pd.read_csv(uploaded_file)

        missing_features = [
            column for column in FEATURE_COLUMNS
            if column not in uploaded_data.columns
        ]

        if missing_features:
            st.error(
                "The uploaded CSV is missing required columns: "
                + ", ".join(missing_features)
            )
        elif uploaded_data.empty:
            st.warning("The uploaded CSV contains no student records.")
        else:
            batch_features = uploaded_data[FEATURE_COLUMNS].copy()

            # Convert invalid text to NaN, then fill missing values
            # using medians learned from the training dataset.
            for column in FEATURE_COLUMNS:
                batch_features[column] = pd.to_numeric(
                    batch_features[column],
                    errors="coerce"
                )

            invalid_counts = batch_features.isna().sum()
            total_invalid = int(invalid_counts.sum())

            batch_features = batch_features.fillna(training_medians)

            batch_predictions = predict_marks(batch_features)

            output_data = uploaded_data.copy()
            output_data["Predicted_Final_Marks"] = np.round(
                batch_predictions, 2
            )

            st.success(
                f"Predictions generated for {len(output_data)} students."
            )

            if total_invalid > 0:
                st.warning(
                    f"{total_invalid} missing or non-numeric feature value(s) "
                    "were replaced with the corresponding training-dataset median."
                )

            st.subheader("Predicted Marks Preview")
            st.dataframe(output_data, use_container_width=True)

            csv_output = output_data.to_csv(index=False).encode("utf-8")

            st.download_button(
                label="⬇️ Download Predicted Marks CSV",
                data=csv_output,
                file_name="student_marks_predictions.csv",
                mime="text/csv",
                type="primary",
                use_container_width=True
            )

    except Exception as error:
        st.error(f"Could not process the uploaded CSV: {error}")


st.divider()
st.caption(
    "Model: Linear Regression | Training data: "
    "student_marks_prediction_dataset.csv | Output marks are clipped to [0, 100]."
)
