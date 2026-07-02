import gradio as gr
import pandas as pd
import joblib
from pathlib import Path
from sklearn.preprocessing import LabelEncoder


# -----------------------------
# Mappings
# -----------------------------
BASE_DIR = Path(__file__).resolve().parent

label_encoder = joblib.load(BASE_DIR / "label_encoder.pkl")
rf_model = joblib.load(BASE_DIR / "rf_model.pkl")

gender_map = {
    "Female": 0,
    "Male": 1
}

yes_no_map = {
    "No": 0,
    "Yes": 1
}

attendance_map = {
    "Evening": 0,
    "Daytime": 1
}

marital_map = {
    "Single": 1,
    "Married": 2,
    "Widower": 3,
    "Divorced": 4,
    "Facto Union": 5,
    "Legally Separated": 6
}

# NOTE:
# Replace these with the codes from your dataset if different.
application_mode_map = {
    "1st Phase General": 1,
    "Ordinance": 2,
    "International Student": 15,
    "Other": 39
}


# -----------------------------
# Prediction Function
# -----------------------------

def predict_student(
    gender,
    age,
    scholarship,
    debtor,
    tuition,
    admission_grade,
    first_grade,
    second_grade,
    first_approved,
    second_approved,
    first_enrolled,
    second_enrolled,
    previous_grade,
    displaced,
    second_evaluations,
    application_order,
    marital_status,
    second_without_eval,
    attendance,
    first_without_eval,
    previous_qualification,
    second_credited,
    application_mode
):

    row = pd.DataFrame([{

        "curricular_units_2nd_sem_approved": second_approved,

        "curricular_units_2nd_sem_grade": second_grade,

        "curricular_units_1st_sem_approved": first_approved,

        "curricular_units_1st_sem_grade": first_grade,

        "tuition_fees_up_to_date": yes_no_map[tuition],

        "scholarship_holder": yes_no_map[scholarship],

        "debtor": yes_no_map[debtor],

        "age_at_enrollment": age,

        "gender": gender_map[gender],

        "application_mode": application_mode_map[application_mode],

        "curricular_units_2nd_sem_enrolled": second_enrolled,

        "curricular_units_1st_sem_enrolled": first_enrolled,

        "admission_grade": admission_grade,

        "displaced": yes_no_map[displaced],

        "previous_qualification_grade": previous_grade,

        "curricular_units_2nd_sem_evaluations": second_evaluations,

        "application_order": application_order,

        "marital_status": marital_map[marital_status],

        "curricular_units_2nd_sem_without_evaluations": second_without_eval,

        "daytime_evening_attendance": attendance_map[attendance],

        "curricular_units_1st_sem_without_evaluations": first_without_eval,

        "previous_qualification": previous_qualification,

        "curricular_units_2nd_sem_credited": second_credited

    }])

    prediction = rf_model.predict(row)[0]

    probability = rf_model.predict_proba(row)[0]

    confidence = probability.max()

    label = label_encoder.inverse_transform([prediction])[0]

    return (
        f"Prediction: {label}\n\n"
        f"Confidence: {confidence:.2%}"
    )


# -----------------------------
# Interface
# -----------------------------

demo = gr.Interface(
    fn=predict_student,

    inputs=[

        gr.Dropdown(["Female", "Male"], label="Gender"),

        gr.Number(label="Age at Enrollment"),

        gr.Dropdown(["No", "Yes"], label="Scholarship Holder"),

        gr.Dropdown(["No", "Yes"], label="Debtor"),

        gr.Dropdown(["No", "Yes"], label="Tuition Fees Up To Date"),

        gr.Number(label="Admission Grade"),

        gr.Number(label="1st Semester Grade"),

        gr.Number(label="2nd Semester Grade"),

        gr.Number(label="1st Semester Approved"),

        gr.Number(label="2nd Semester Approved"),

        gr.Number(label="1st Semester Enrolled"),

        gr.Number(label="2nd Semester Enrolled"),

        gr.Number(label="Previous Qualification Grade"),

        gr.Dropdown(["No", "Yes"], label="Displaced"),

        gr.Number(label="2nd Semester Evaluations"),

        gr.Number(label="Application Order"),

        gr.Dropdown(
            ["Single", "Married", "Widower", "Divorced",
             "Facto Union", "Legally Separated"],
            label="Marital Status"
        ),

        gr.Number(label="2nd Semester Without Evaluations"),

        gr.Dropdown(
            ["Daytime", "Evening"],
            label="Attendance"
        ),

        gr.Number(label="1st Semester Without Evaluations"),

        gr.Number(label="Previous Qualification"),

        gr.Number(label="2nd Semester Credited"),

        gr.Dropdown(
            ["1st Phase General",
             "Ordinance",
             "International Student",
             "Other"],
            label="Application Mode"
        )

    ],

    outputs=gr.Textbox(label="Prediction"),

    title="Student Dropout Prediction",

    description="Predict whether a student will Dropout, Enroll or Graduate using a Random Forest model."

)


if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)