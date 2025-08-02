import numpy as np
import pickle
import streamlit as st

# Load the model and scaler
classifier = pickle.load(open("diabetes.sav", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

def prediction(input_data):
    # Use them
    np_array = np.asarray(input_data)
    input_data_reshaped = np_array.reshape(1, -1)

    std_data = scaler.transform(input_data_reshaped)
    print("Scaled data:", std_data)

    prediction = classifier.predict(std_data)
    print("Prediction:", prediction)

    if prediction[0] == 0:
        return'The person is not diabetic'
    else:
        return'The person is diabetic'

def main():

    st.title("Diabetes Prediction")

    col1, col2, col3 = st.columns(3)

    with col1:
        pregnancies = st.text_input("Number of pregnancies:- ")

    with col2:
        Gulucose = st.text_input("Gulucose level:- ")

    with col3:
        Blood_pressure = st.text_input("Blood pressure value:- ")

    with col1:
        Skin_thickness = st.text_input("Skin thickness value:- ")

    with col2:
        Insulin = st.text_input("Insulin level:- ")

    with col3:
        BMI = st.text_input("BMI value:- ")

    with col1:
        Diabetespedigree = st.text_input("Diabetes pedigree function value:- ")

    with col2:
        age = st.text_input("Age of the person:- ")

    diagnosis = ""

    if st.button("Diabetes test result"):
        diagnosis = prediction([pregnancies, Gulucose, Blood_pressure, Skin_thickness, Insulin, BMI, Diabetespedigree, age])

    st.success(diagnosis)

if __name__ == "__main__":
    main()