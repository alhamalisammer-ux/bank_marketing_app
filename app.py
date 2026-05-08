import streamlit as st
import pandas as pd
import pickle

st.title("Bank Marketing Deposit Prediction App")

st.write("This app predicts whether a customer will subscribe to a bank term deposit.")

# Load files
model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))
columns = pickle.load(open("columns.pkl", "rb"))

# Fix sklearn version issue
if hasattr(model, "estimators_"):
    for estimator in model.estimators_:
        if not hasattr(estimator, "monotonic_cst"):
            estimator.monotonic_cst = None

st.subheader("Customer Information")

age = st.number_input("Age", min_value=18, max_value=100, value=30)

job = st.selectbox(
    "Job",
    [
        "admin.", "blue-collar", "entrepreneur", "housemaid",
        "management", "retired", "self-employed", "services",
        "student", "technician", "unemployed"
    ]
)

marital = st.selectbox("Marital Status", ["married", "single", "divorced"])
education = st.selectbox("Education", ["primary", "secondary", "tertiary"])
default = st.selectbox("Has Credit Default?", ["no", "yes"])

balance = st.number_input("Balance", value=0)

housing = st.selectbox("Has Housing Loan?", ["no", "yes"])
loan = st.selectbox("Has Personal Loan?", ["no", "yes"])
contact = st.selectbox("Contact Type", ["cellular", "telephone"])

day = st.slider("Last Contact Day", 1, 31, 15)

month = st.selectbox(
    "Month",
    ["jan", "feb", "mar", "apr", "may", "jun",
     "jul", "aug", "sep", "oct", "nov", "dec"]
)

duration = st.number_input("Contact Duration", value=100)
campaign = st.number_input("Campaign Contacts", min_value=1, value=1)
pdays = st.number_input("Days Since Previous Contact", value=-1)
previous = st.number_input("Previous Contacts", min_value=0, value=0)

poutcome = st.selectbox("Previous Outcome", ["failure", "success", "other"])

input_data = pd.DataFrame({
    "age": [age],
    "job": [job],
    "marital": [marital],
    "education": [education],
    "default": [default],
    "balance": [balance],
    "housing": [housing],
    "loan": [loan],
    "contact": [contact],
    "day": [day],
    "month": [month],
    "duration": [duration],
    "campaign": [campaign],
    "pdays": [pdays],
    "previous": [previous],
    "poutcome": [poutcome]
})

input_encoded = pd.get_dummies(input_data, drop_first=True)
input_encoded = input_encoded.reindex(columns=columns, fill_value=0)
input_scaled = scaler.transform(input_encoded)

if st.button("Predict"):
    prediction = model.predict(input_scaled)[0]

    if prediction == 1:
        st.success("Prediction: The customer is likely to subscribe.")
    else:
        st.error("Prediction: The customer is not likely to subscribe.")