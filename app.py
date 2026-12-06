from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).parent
FEATURES = ["Age", "EstimatedSalary"]


@st.cache_resource
def load_artifacts():
    return joblib.load(ROOT / "model.pkl"), joblib.load(ROOT / "scaler.pkl")


def predict(model, scaler, age, salary):
    """Return (label, probability of purchase)."""
    row = scaler.transform(pd.DataFrame([[age, salary]], columns=FEATURES))
    return int(model.predict(row)[0]), float(model.predict_proba(row)[0][1])


st.set_page_config(page_title="Customer Purchase Prediction", page_icon="🛒")
st.title("🛒 Customer Purchase Prediction")
st.write("Predict whether a customer will purchase based on age and estimated salary.")

model, scaler = load_artifacts()

age = st.slider("Age", 18, 60, 35)
salary = st.number_input("Estimated salary", min_value=1000, max_value=500000, value=60000, step=1000)

if st.button("Predict"):
    label, p_buy = predict(model, scaler, age, salary)
    if label == 1:
        st.success("Customer WILL purchase 🎉")
    else:
        st.warning("Customer will NOT purchase ❌")
    st.subheader("Probability")
    st.progress(p_buy, text=f"Purchase: {p_buy * 100:.1f}%")
    st.write(f"No purchase: {(1 - p_buy) * 100:.1f}%")
    if age < 18 or age > 60 or salary < 20000 or salary > 120000:
        st.info("Input is outside the range of the training data (age 18-60, salary 20k-120k); treat this prediction with caution.")
