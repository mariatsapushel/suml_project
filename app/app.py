import streamlit as st
from predict import predict

st.title("Iris Species Predictor")
st.write("Enter iris measurements to predict its species")

sepal_length = st.number_input("Sepal length (cm)", min_value=0.0, value=None, step=0.1)
sepal_width = st.number_input("Sepal width (cm)", min_value=0.0, value=None, step=0.1)
petal_length = st.number_input("Petal length (cm)", min_value=0.0, value=None, step=0.1)
petal_width = st.number_input("Petal width (cm)", min_value=0.0, value=None, step=0.1)

if st.button("Predict"):
    features = [sepal_length, sepal_width, petal_length, petal_width]
    if None in features:
        st.warning("Fill in all measurements for correct prediction")
    else:
        species = predict(features)
        st.success(f"Predicted species: {species}")
