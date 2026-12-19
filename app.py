
import streamlit as st
import numpy as np
import joblib

st.set_page_config(page_title="Iris Flower Prediction", page_icon="🌸")

model = joblib.load("model.joblib")

st.title("🌸 Iris Flower Prediction")
st.write("Enter flower measurements to predict its species.")

sepal_length = st.number_input("Sepal Length", 0.0, 10.0, 5.1)
sepal_width = st.number_input("Sepal Width", 0.0, 10.0, 3.5)
petal_length = st.number_input("Petal Length", 0.0, 10.0, 1.4)
petal_width = st.number_input("Petal Width", 0.0, 10.0, 0.2)

if st.button("Predict"):
    data = np.array([[
        sepal_length,
        sepal_width,
        petal_length,
        petal_width
    ]])

    prediction = model.predict(data)[0]

    flowers = ["Setosa", "Versicolor", "Virginica"]

    st.success("Predicted Flower: " + flowers[prediction])
