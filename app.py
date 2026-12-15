import os
import joblib
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from flask import Flask, render_template, request
from datetime import datetime


app = Flask(__name__)

# Load trained Random Forest pipeline
MODEL_PATH = "results/best_energy_baseline_compressed.joblib"

model = joblib.load(MODEL_PATH)

# Load processed dataset
df = pd.read_csv("data/steel_energy_processed.csv")

# Create plot directory
os.makedirs("static/plots", exist_ok=True)


# Generate dashboard visualizations
def generate_dashboard_plots():

    # 1. Energy consumption by hour
    plt.figure(figsize=(9, 5))

    hourly_energy = df.groupby("hour")["Usage_kWh"].mean()

    sns.lineplot(
        x=hourly_energy.index,
        y=hourly_energy.values,
        marker="o"
    )

    plt.title("Average Energy Consumption by Hour")
    plt.xlabel("Hour")
    plt.ylabel("Energy Consumption (kWh)")
    plt.tight_layout()

    plt.savefig("static/plots/hourly_energy.png")
    plt.close()

    # 2. Energy consumption by load type
    plt.figure(figsize=(8, 5))

    load_energy = df.groupby("Load_Type")["Usage_kWh"].mean()

    sns.barplot(
        x=load_energy.index,
        y=load_energy.values
    )

    plt.title("Average Energy Consumption by Load Type")
    plt.xlabel("Load Type")
    plt.ylabel("Energy Consumption (kWh)")
    plt.xticks(rotation=15)

    plt.tight_layout()

    plt.savefig("static/plots/load_type_energy.png")
    plt.close()

    # 3. Correlation heatmap
    plt.figure(figsize=(11, 7))

    numeric_df = df.select_dtypes(include="number")

    sns.heatmap(
        numeric_df.corr(),
        annot=True,
        cmap="coolwarm",
        fmt=".2f"
    )

    plt.title("Feature Correlation Heatmap")
    plt.tight_layout()

    plt.savefig("static/plots/correlation_heatmap.png")
    plt.close()


# Generate plots when application starts
generate_dashboard_plots()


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

            lagging_reactive = float(
                request.form["lagging_reactive"]
            )

            leading_reactive = float(
                request.form["leading_reactive"]
            )

            lagging_pf = float(
                request.form["lagging_pf"]
            )

            leading_pf = float(
                request.form["leading_pf"]
            )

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

            # Prepare input in exact training column order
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

    app.run(
        debug=True,
        port=5000
    )