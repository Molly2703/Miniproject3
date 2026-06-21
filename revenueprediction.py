import streamlit as st
import pandas as pd
import joblib

model = joblib.load("youtube_revenue_model.pkl")
scaler = joblib.load("scaler.pkl")

st.title("YouTube Ad Revenue Predictor")

st.write("Predict revenue based on video details")

watch_time = st.number_input(
    "Watch Time Minutes",
    min_value=0.0
)

likes = st.number_input(
    "Likes",
    min_value=0
)

comments = st.number_input(
    "Comments",
    min_value=0
)

subscribers = st.number_input(
    "Subscribers",
    min_value=0
)

video_length = st.number_input(
    "Video Length (minutes)",
    min_value=0.0
)

if st.button("Predict Revenue"):

    input_data = pd.DataFrame({
        'watch_time_minutes':[watch_time],
        'likes':[likes],
        'comments':[comments],
        'subscribers':[subscribers],
        'video_length_minutes':[video_length]
    })

    input_scaled = scaler.transform(input_data)

    prediction = model.predict(input_scaled)

    st.success(
        f"Predicted Revenue: ${prediction[0]:.2f}"
    )