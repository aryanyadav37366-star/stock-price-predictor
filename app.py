import streamlit as st
import pickle
import numpy as np

# Load model & scaler
model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

# Title
st.title("📈 Stock Price Predictor (Decision Tree Model)")

st.write("Enter the stock details below:")

# Input fields
open_price = st.number_input("Open Price")
high_price = st.number_input("High Price")
low_price = st.number_input("Low Price")
volume = st.number_input("Volume")

sma_20 = st.number_input("SMA 20")
sma_50 = st.number_input("SMA 50")

ema_12 = st.number_input("EMA 12")
ema_26 = st.number_input("EMA 26")

macd = st.number_input("MACD")
signal_line = st.number_input("Signal Line")

rsi = st.number_input("RSI (14)")

bb_mid = st.number_input("Bollinger Band Mid")
bb_upper = st.number_input("Bollinger Band Upper")
bb_lower = st.number_input("Bollinger Band Lower")

# Prediction button
if st.button("Predict Closing Price"):

    input_data = np.array([[ 
        open_price, high_price, low_price, volume,
        sma_20, sma_50,
        ema_12, ema_26,
        macd, signal_line,
        rsi,
        bb_mid, bb_upper, bb_lower
    ]])

    # Scale input
    input_scaled = scaler.transform(input_data)

    # Predict
    prediction = model.predict(input_scaled)

    st.success(f"📊 Predicted Closing Price: {prediction[0]:.2f}")