import streamlit as st
import pandas as pd
import joblib

@st.cache_resource
def load_model():
    return joblib.load("house_price_model.pkl")

model = load_model()

st.title("🏠 Ames House Price Predictor")
st.write("Enter the house details below and click **Predict Price**.")

overall_qual  = st.slider("Overall Quality (1 = Poor, 10 = Excellent)", 1, 10, 6)
gr_liv_area   = st.number_input("Living Area (sq ft)", 300, 6000, 1500)
garage_cars   = st.number_input("Garage Capacity (cars)", 0, 5, 2)
total_bsmt_sf = st.number_input("Total Basement Area (sq ft)", 0, 6500, 1000)
year_built    = st.number_input("Year Built", 1870, 2026, 2000)
full_bath     = st.number_input("Full Bathrooms", 0, 5, 2)
totrms        = st.number_input("Total Rooms Above Ground", 1, 15, 6)
fireplaces    = st.number_input("Fireplaces", 0, 4, 1)

central_air   = st.selectbox("Central Air", ["Yes", "No"])
kitchen_qual  = st.selectbox("Kitchen Quality",
                             ["Excellent", "Good", "Typical/Average", "Fair", "Poor"])

air_encoded     = 1 if central_air == "Yes" else 0
kitchen_map     = {"Excellent": 5, "Good": 4, "Typical/Average": 3, "Fair": 2, "Poor": 1}
kitchen_encoded = kitchen_map[kitchen_qual]

FEATURES = ["Overall Qual", "Gr Liv Area", "Garage Cars", "Total Bsmt SF",
            "Year Built", "Full Bath", "TotRms AbvGrd", "Fireplaces",
            "Central Air", "Kitchen Qual"]

if st.button("Predict Price"):
    values = [[overall_qual, gr_liv_area, garage_cars, total_bsmt_sf,
               year_built, full_bath, totrms, fireplaces,
               air_encoded, kitchen_encoded]]
    X_new = pd.DataFrame(values, columns=FEATURES)
    price = model.predict(X_new)[0]
    st.success(f"Estimated Price: ${price:,.0f}")