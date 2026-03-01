from flask import Flask, render_template, request
import pandas as pd
import pickle
import numpy as np

app = Flask(__name__)

# Load dataset
df = pd.read_csv("city_day.csv")
df = df.dropna()

# Load trained model
model = pickle.load(open("model.pkl", "rb"))

@app.route("/")
def home():
    cities = sorted(df["City"].unique())
    return render_template("index.html", cities=cities)

@app.route("/predict", methods=["POST"])
def predict():
    city = request.form["city"]

    pm25 = float(request.form["pm25"])
    pm10 = float(request.form["pm10"])
    no = float(request.form["no"])
    no2 = float(request.form["no2"])
    nox = float(request.form["nox"])
    co = float(request.form["co"])
    so2 = float(request.form["so2"])
    o3 = float(request.form["o3"])

    # Prediction
    features = np.array([[pm25, pm10, no, no2, nox, co, so2, o3]])
    predicted = int(model.predict(features)[0])

    # Get actual AQI from dataset (latest entry of selected city)
    city_data = df[df["City"] == city]

    if not city_data.empty:
        latest = city_data.iloc[-1]
        actual = int(latest["AQI"])
    else:
        actual = "No Data"

    return render_template(
        "result.html",
        city=city,
        actual=actual,
        predicted=predicted
    )

if __name__ == "__main__":
    app.run(debug=True)