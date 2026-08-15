from flask import Flask, render_template, request
import pandas as pd
import joblib

app = Flask(__name__)

# Load pipeline
pipeline = joblib.load("student_pipeline.pkl")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    data = pd.DataFrame([{
        "Gender": request.form["gender"],
        "Parental_Education": request.form["parental_education"],
        "Study_Hours_Per_Week": float(request.form["study_hours"]),
        "Attendance_Percentage": float(request.form["attendance"]),
        "Previous_Score": float(request.form["previous_score"]),
        "Sleep_Hours": float(request.form["sleep_hours"]),
        "Internet_Access": request.form["internet_access"],
        "Extracurricular_Activities": request.form["activities"]
    }])

    prediction = pipeline.predict(data)[0]

    return render_template(
        "index.html",
        prediction=round(prediction, 2)
    )

if __name__ == "__main__":
    app.run(debug=True)