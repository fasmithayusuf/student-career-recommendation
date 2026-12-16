
from flask import Flask, render_template, request
import joblib
import pandas as pd

app = Flask(__name__)

# Load trained ML model
model_package = joblib.load(
    "student_career_recommendation_model (1).pkl"
)

model = model_package["model"]
feature_columns = model_package["feature_columns"]

print("ML Model Loaded Successfully!")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    student_name = request.form.get("student_name", "").strip()

    # Only the fields displayed in the website
    numeric_fields = [
        "programming",
        "math",
        "communication",
        "creativity",
        "biology",
        "leadership",
        "problem_solving",
        "analytical",
        "technical_hands_on",
        "riasec_realistic",
        "riasec_investigative",
        "riasec_artistic",
        "riasec_social",
        "riasec_enterprising",
        "riasec_conventional"
    ]

    try:
        # Initialize all model features
        student_data = {
            column: 0 for column in feature_columns
        }

        # Add submitted ratings
        for field in numeric_fields:
            student_data[field] = float(request.form[field])

        # Degree encoding
        degree = request.form["degree"]
        degree_column = "degree_" + degree

        if degree_column in student_data:
            student_data[degree_column] = 1

        # Create DataFrame
        student_df = pd.DataFrame(
            [student_data],
            columns=feature_columns
        )

        # Predict career
        prediction = model.predict(student_df)[0]

        # Prediction probabilities
        probabilities = model.predict_proba(student_df)[0]

        classes = model.classes_

        # Top 3 recommendations
        top_indices = probabilities.argsort()[::-1][:3]

        top_careers = [
            (
                str(classes[i]),
                round(float(probabilities[i]) * 100, 2)
            )
            for i in top_indices
        ]

        confidence = top_careers[0][1]

        return render_template(
            "result.html",
            student_name=student_name,
            recommended_career=str(prediction),
            confidence=confidence,
            top_recommendations=top_careers
        )

    except Exception as error:
        print("Prediction Error:", error)

        return """
        <h2>Something went wrong!</h2>
        <p>Please check the entered details and try again.</p>
        <a href="/">Go Back</a>
        """, 400


if __name__ == "__main__":
    app.run(debug=True)
