from flask import Flask, render_template, request
import numpy as np
import joblib

# Initialize Flask app
app = Flask(__name__)

# Load trained model and scaler
model = joblib.load("model/breast_cancer_model.pkl")
scaler = joblib.load("model/scaler.pkl")

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    if request.method == "POST":
        try:
            # Collect user inputs
            features = [
                float(request.form["mean_radius"]),
                float(request.form["mean_texture"]),
                float(request.form["mean_perimeter"]),
                float(request.form["mean_area"]),
                float(request.form["mean_smoothness"])
            ]
            
            # Convert to array and scale
            features_array = np.array(features).reshape(1, -1)
            features_scaled = scaler.transform(features_array)

            # Predict
            result = model.predict(features_scaled)[0]
            prediction = "Malignant" if result == 0 else "Benign"

        except Exception as e:
            prediction = f"Error: {str(e)}"

    return render_template("index.html", prediction=prediction)

if __name__ == "__main__":
    app.run(debug=True)
