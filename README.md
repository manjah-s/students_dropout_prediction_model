# Student Dropout Prediction

A Gradio web app for predicting student outcomes (Dropout/Enroll/Graduate) using a trained Random Forest model.

## Project structure

- `app.py` — Gradio application entry point.
- `student_dropout_model.pkl` — serialized trained Random Forest model.
- `label_encoder.pkl` — fitted label encoder used to convert model predictions back to class names.
- `rf_model.pkl` — compatibility copy of the model file used by older app references.
- `requirements.txt` — Python dependencies required to run the app.
- `cleaned_student_data.csv` — dataset used for analysis and model training.

## Requirements

- Python 3.10+ (tested with Python 3.13)
- `pip` for dependency installation

## Installation

```bash
cd 'Student Dropout and Academic Success'
pip install -r requirements.txt
```

## Run locally

```bash
cd 'Student Dropout and Academic Success'
python app.py
```

Then open the local Gradio link shown in the terminal.

## App features

The web interface lets you enter student information for:

- Gender
- Age at enrollment
- Scholarship status
- Debtor status
- Tuition fee status
- Admission and semester grades
- Enrolled/approved/credited units
- Qualification grade
- Displacement status
- Application order and mode
- Marital status
- Attendance type

The app returns:

- `Prediction`: model output label
- `Confidence`: probability of the predicted class

## Deployment notes

For Hugging Face Spaces or other hosting environments:

- Ensure `requirements.txt` is included.
- Push the full project folder with `app.py`, the `.pkl` files, and `README.md`.
- The app is configured to launch on `0.0.0.0:7860` when run directly.

## Model details

- Model type: Random Forest classifier
- Trained using scikit-learn
- Output classes are decoded from the saved label encoder

## Troubleshooting

- If the app fails with `ModuleNotFoundError: No module named 'gradio'`, reinstall dependencies with `pip install -r requirements.txt`.
- If the model file is missing, verify that `student_dropout_model.pkl` and `label_encoder.pkl` exist in the project folder.
- If deployment reports a version mismatch for scikit-learn, you may need to pin compatible versions or rebuild the model with the deployed scikit-learn version.

## License

This project is provided as-is for educational use.
# students_dropout_prediction_model
# students_dropout_prediction_model
