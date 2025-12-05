📌 Credit Card Fraud Detection — ML Model + Live REST API

This project is a complete end-to-end credit card fraud detection system built using Machine Learning and deployed as a production-ready REST API.

It uses the Kaggle Credit Card Fraud Dataset, trains a model, and exposes a /predict endpoint for real-time fraud classification.

🌐 Live API

🔗 https://fraud-detection-api-4.onrender.com

This link proves your backend is deployed and working online.

🔍 How to Use the API
1️⃣ Check if the API is running

Open in browser:

https://fraud-detection-api-4.onrender.com


You should see:

{"message": "Fraud Detection API is running", "status": "ok"}

2️⃣ Make a Prediction

Send a POST request:

URL:

https://fraud-detection-api-4.onrender.com/predict


Body (JSON):

{
  "features": [0.23, -0.12, 1.45, 2.31, ...]
}


Response:

{
  "prediction": 0
}


Where:

1 → Fraud

0 → Legitimate Transaction

You can test it using Postman, cURL, or any frontend.

🚀 Project Overview

Trained a machine learning model on 284,807+ credit card transactions

Highly imbalanced dataset (fraud = 0.17%)

Performed preprocessing + scaling

Trained ML model using Scikit-learn

Deployed a production API using:

Flask

Gunicorn

Render Cloud Hosting

API predicts whether a transaction is fraudulent in real time

📁 Project Structure
fraud_detection_project/
│
├── api/
│   └── app.py                # Flask API
│
├── model/
│   ├── fraud_model.joblib    # ML model
│   └── scaler.joblib         # Standard scaler
│
├── src/
│   └── train_model.py        # Model training script
│
├── requirements.txt          # Dependencies
└── Procfile                  # Required by Render for deployment

🧠 ML Model Details

Algorithm: Logistic Regression (or whatever you used)

Features scaled using StandardScaler

Model trained to classify:

1 → Fraud

0 → Not Fraud

Joblib used for serialization

🛠 Tech Used

Python

Flask

Scikit-learn

NumPy

Joblib

Postman

Render (Cloud Deployment)

Gunicorn (Production WSGI Server)
