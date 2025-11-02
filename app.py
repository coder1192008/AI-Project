# app.py
from flask import Flask, request, jsonify, render_template_string
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

CSV_PATH = "Indian_AQI_Breakpoints_and_Formula.csv"

app = Flask(__name__)

# Load CSV and prepare model (run once at startup)
df = pd.read_csv(CSV_PATH)

def calculate_sub_index(pollutant, concentration):
    data = df[df["Pollutant"] == pollutant].reset_index(drop=True)
    mask = (concentration >= data["C_low"]) & (concentration <= data["C_high"])
    if mask.any():
        row = data.loc[mask].iloc[0]
        I = np.interp(concentration, [row["C_low"], row["C_high"]], [row["I_low"], row["I_high"]])
        return int(round(I)), row["Category"], row.get("Health_Impact", "")
    else:
        return 500, "Severe", "Extremely unhealthy air quality."

# Prepare data for ML
df["C_mid"] = (df["C_low"] + df["C_high"]) / 2
df["I_mid"] = (df["I_low"] + df["I_high"]) / 2
encoded_pollutants = pd.get_dummies(df["Pollutant"])
X = pd.concat([df["C_mid"], encoded_pollutants], axis=1)
y = df["I_mid"]

model = LinearRegression()
# if small dataset, training at startup is fine
model.fit(X, y)

# small HTML form
HTML_FORM = """
<!doctype html>
<title>AQI Predictor</title>
<h2>AQI Predictor</h2>
<form action="/predict" method="post">
  {% for p in pollutants %}
    <label>{{p}} (µg/m³):</label>
    <input name="{{p}}" value="0"><br>
  {% endfor %}
  <button type="submit">Predict</button>
</form>
"""

@app.route("/", methods=["GET"])
def index():
    pollutants = ["PM2.5","PM10","NO2","SO2","CO","O3"]
    return render_template_string(HTML_FORM, pollutants=pollutants)

@app.route("/predict", methods=["POST"])
def predict():
    pollutants = ["PM2.5","PM10","NO2","SO2","CO","O3"]
    # read concentrations from form data or JSON
    inputs = {}
    for p in pollutants:
        val = request.form.get(p) or (request.json.get(p) if request.is_json else None)
        try:
            inputs[p] = float(val) if val is not None else 0.0
        except Exception:
            inputs[p] = 0.0

    results = {p: calculate_sub_index(p, c) for p, c in inputs.items()}
    aqi_values = np.array([v[0] for v in results.values()])
    final_aqi = int(np.max(aqi_values))
    worst_pollutant = list(results.keys())[int(np.argmax(aqi_values))]
    final_category = results[worst_pollutant][1]
    final_message = results[worst_pollutant][2]

    # ML prediction - build input rows similar to training features
    enc_cols = list(encoded_pollutants.columns)
    ml_rows = []
    for pollutant, conc in inputs.items():
        row = [conc] + [1.0 if pollutant == col else 0.0 for col in enc_cols]
        ml_rows.append(row)
    ml_df = pd.DataFrame(ml_rows, columns=["C_mid"] + enc_cols)
    ml_predictions = model.predict(ml_df)
    ml_predicted_aqi = float(np.mean(ml_predictions))

    def improvement_suggestions(worst):
        tips = {
            "PM2.5": "Reduce vehicle idling, switch to public transport, use air purifiers indoors.",
            "PM10": "Avoid construction dust exposure, plant trees, and ensure wet sweeping.",
            "NO2": "Limit diesel vehicles, promote EVs, and avoid burning fuels indoors.",
            "SO2": "Use cleaner fuels (CNG/LPG), avoid coal burning, and check industrial emissions.",
            "CO": "Ensure good ventilation and avoid enclosed vehicle idling.",
            "O3": "Avoid using chemical sprays, reduce NOx and VOC emissions.",
        }
        return tips.get(worst, "Maintain clean air practices and reduce emissions.")

    suggestion_text = improvement_suggestions(worst_pollutant)

    response = {
        "inputs": inputs,
        "interpolation_results": {p: {"AQI": res[0], "Category": res[1]} for p, res in results.items()},
        "final_aqi_interpolation": final_aqi,
        "final_category": final_category,
        "ml_predicted_aqi": ml_predicted_aqi,
        "dominant_pollutant": worst_pollutant,
        "health_message": final_message,
        "improvement_tip": suggestion_text
    }
    # return JSON for API calls; if form posted, show same JSON
    return jsonify(response)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
