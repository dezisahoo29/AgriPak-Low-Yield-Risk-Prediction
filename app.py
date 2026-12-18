import os
import joblib
import pandas as pd

from flask import Flask, render_template, request
from datetime import datetime

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "results",
    "best_energy_baseline_compressed.joblib"
)

# Load trained Random Forest pipeline
model = joblib.load(MODEL_PATH)


# Home page
@app.route("/")
def home():
    return render_template("index.html")


# Dashboard page
@app.route("/dashboard")
def dashboard():
    return render_template("dashboard.html")


# Prediction page
@app.route("/predict", methods=["GET", "POST"])
def predict():

    prediction = None
    error = None

    if request.method == "POST":

        try:
            date_value = request.form["date"]
            time_value = request.form["time"]

            dt = datetime.strptime(
                date_value + " " + time_value,
                "%Y-%m-%d %H:%M"
            )

            lagging_reactive = float(request.form["lagging_reactive"])
            leading_reactive = float(request.form["leading_reactive"])
            lagging_pf = float(request.form["lagging_pf"])
            leading_pf = float(request.form["leading_pf"])

            load_type = request.form["load_type"]

            if lagging_pf <= 0:
                raise ValueError(
                    "Lagging Power Factor must be greater than zero."
                )

            if not 0 <= lagging_pf <= 100 or not 0 <= leading_pf <= 100:
                raise ValueError(
                    "Power Factor values must be between 0 and 100."
                )

            if lagging_reactive < 0 or leading_reactive < 0:
                raise ValueError(
                    "Reactive power values cannot be negative."
                )

            # Calculate engineered features
            hour = dt.hour
            day_of_week = dt.strftime("%A")
            month = dt.month
            is_weekend = int(dt.weekday() >= 5)

            nsm = (
                dt.hour * 3600
                + dt.minute * 60
                + dt.second
            )

            power_factor_ratio = leading_pf / lagging_pf

            # Prepare model input
            input_data = pd.DataFrame([{
                "Lagging_Current_Reactive.Power_kVarh": lagging_reactive,
                "Leading_Current_Reactive_Power_kVarh": leading_reactive,
                "Lagging_Current_Power_Factor": lagging_pf,
                "Leading_Current_Power_Factor": leading_pf,
                "NSM": nsm,
                "Load_Type": load_type,
                "hour": hour,
                "day_of_week": day_of_week,
                "month": month,
                "is_weekend": is_weekend,
                "Power_Factor_Ratio": power_factor_ratio
            }])

            result = model.predict(input_data)[0]

            prediction = round(float(result), 4)

        except ValueError as e:
            error = str(e)

        except Exception:
            error = "Unable to generate prediction. Please check your inputs."

    return render_template(
        "predict.html",
        prediction=prediction,
        error=error
    )


if __name__ == "__main__":
    app.run(debug=False, port=5000)