import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.ensemble import RandomForestClassifier

from imblearn.over_sampling import SMOTE
import joblib
import os

DATA_PATH = os.path.join("data", "creditcard.csv")
MODEL_PATH = os.path.join("src", "fraud_model.joblib")
SCALER_PATH = os.path.join("src", "scaler.joblib")

def load_data(path=DATA_PATH):
    df = pd.read_csv(path)
    return df

def preprocess(df):
    X = df.drop(columns=["Class"])
    y = df["Class"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = X_train.copy()
    X_test_scaled = X_test.copy()

    cols_to_scale = ["Time", "Amount"]
    X_train_scaled[cols_to_scale] = scaler.fit_transform(X_train[cols_to_scale])
    X_test_scaled[cols_to_scale] = scaler.transform(X_test[cols_to_scale])

    smote = SMOTE(random_state=42)
    X_resampled, y_resampled = smote.fit_resample(X_train_scaled, y_train)

    return X_resampled, X_test_scaled, y_resampled, y_test, scaler

def train_model(X_train, y_train):
    model = RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        class_weight="balanced_subsample"
    )
    model.fit(X_train, y_train)
    return model

def evaluate(model, X_test, y_test):
    y_pred = model.predict(X_test)
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
    print("\nClassification Report:\n", classification_report(y_test, y_pred))

def save_artifacts(model, scaler):
    joblib.dump(model, MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    print("Model saved as:", MODEL_PATH)
    print("Scaler saved as:", SCALER_PATH)

def main():
    print("Loading data...")
    df = load_data()

    print("Preprocessing...")
    X_train, X_test, y_train, y_test, scaler = preprocess(df)

    print("Training model...")
    model = train_model(X_train, y_train)

    print("Evaluating...")
    evaluate(model, X_test, y_test)

    print("Saving artifacts...")
    save_artifacts(model, scaler)

if __name__ == "__main__":
    main()
