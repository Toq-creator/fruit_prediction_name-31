import streamlit as st
import pandas as pd
import joblib
from tensorflow.keras.models import load_model
import numpy as np

st.title("Fruit Classification App")

# Load preprocessing tools and model
scaler = joblib.load("scaler.joblib")
try:
    le = joblib.load("label_encoder.joblib")
except:
    le = None
model = load_model("fruit_classifier_model.h5")

# Upload new CSV
uploaded_file = st.file_uploader("Upload CSV to predict", type=["csv"])
if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.write(df.head())

    X = df
    # Apply same preprocessing as training
    X_scaled = scaler.transform(X)  # assumes same columns/features
    y_pred = model.predict(X_scaled)

    if le is not None:
        y_pred_classes = y_pred.argmax(axis=1)
        labels = le.inverse_transform(y_pred_classes)
    else:
        y_pred_classes = y_pred.argmax(axis=1) if y_pred.shape[1] > 1 else (y_pred > 0.5).astype(int)
        labels = y_pred_classes

    df["Predicted"] = labels
    st.write(df)
