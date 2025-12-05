from flask import Flask, request, jsonify
import joblib
import numpy as np
import os

app = Flask(__name__)

MODEL_PATH = os.path.join("src", "fraud_model.joblib")
SCALER_PATH = os.path.join("src", "scaler.joblib")

model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "status": "ok",
        "message": "Fraud Detection API is running"
    })

@app.route("/predict", methods=["POST"])
def predict():
    """
    Expected input:
    {
        "features": [Time, V1, V2, ..., V28, Amount]
    }
    """

    data = request.get_json()

    if not data or "features" not in data:
        return jsonify({"error": "Missing 'features' field."}), 400

    features = np.array(data["features"]).reshape(1, -1)

    if features.shape[1] != 30:
        return jsonify({"error": "Expected 30 features."}), 400

    # Scale Time (col 0) and Amount (col 29)
    time_amount = features[:, [0, 29]]
    time_amount_scaled = scaler.transform(time_amount)

    features_scaled = features.copy()
    features_scaled[:, 0] = time_amount_scaled[:, 0]
    features_scaled[:, 29] = time_amount_scaled[:, 1]

    # Predict
    prediction = model.predict(features_scaled)[0]
    probability = model.predict_proba(features_scaled)[0][1]

    return jsonify({
        "fraud_prediction": int(prediction),
        "fraud_probability": float(probability)
    })

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000)
