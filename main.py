import streamlit as st
import pickle
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import matplotlib.pyplot as plt

# Load model
model = pickle.load(open("ride_cancel_model.pkl", "rb"))

st.set_page_config(page_title="Ride Cancellation Predictor", page_icon="🚖", layout="wide")

# ---------- Styling ----------
st.markdown("""
<style>
.main {background-color: #f4f6f9;}
.block-container {padding-top: 2rem;}
h1, h2, h3 {color: #2c3e50;}
.stButton>button {
    background: linear-gradient(90deg, #4e73df, #1cc88a);
    color: white;
    font-size: 18px;
    border-radius: 10px;
    height: 3em;
    width: 100%;
}
.stButton>button:hover {opacity: 0.9;}
.card {
    background-color: white;
    padding: 20px;
    border-radius: 12px;
    box-shadow: 0 8px 16px rgba(0,0,0,0.1);
}
</style>
""", unsafe_allow_html=True)

# ---------- Header ----------
st.markdown("<h1 style='text-align:center;'> Ride Cancellation Prediction Dashboard</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align:center;'>AI-powered ride risk analysis & decision support</p>", unsafe_allow_html=True)
st.markdown("---")

# ---------- Dataset Labels ----------
locations = sorted([
    "Andheri","Airport Rd","Bandra","Bhandup","Borivali","Byculla","Churchgate",
    "Dadar","Diva","Dombivali","Ghansoli","Govandi","Grant Road","GTB Nagar",
    "Juhu Beach","Kalwa","Kalyan","Kharghar","Kopar","Kurla","Marol Naka",
    "Mulund","Nahur","Neral","Nerul","Parel","Powai","Sanpada","Saki Naka",
    "Thane","Vasai","Vashi","Vile Parle","Virar"
])
days = sorted(["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"])
weather_options = sorted(["Clear","Rainy","Foggy"])

location_map = {name: idx for idx, name in enumerate(locations)}
day_map = {name: idx for idx, name in enumerate(days)}
weather_map = {name: idx for idx, name in enumerate(weather_options)}

# ---------- Layout ----------
col1, col2 = st.columns(2)

with col1:
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.subheader(" Ride Details")
    pickup_label = st.selectbox("Pickup Location", locations)
    drop_label = st.selectbox("Drop Location", locations)
    hour = st.slider("Booking Hour", 0, 23, 18)
    day_label = st.selectbox("Day of Week", days)
    distance = st.number_input("Ride Distance (km)", 1.0, 50.0, 10.0)
    st.markdown("</div>", unsafe_allow_html=True)

with col2:
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.subheader("⭐ Ratings & Conditions")
    driver_rating = st.slider("Driver Rating", 1.0, 5.0, 4.5)
    customer_rating = st.slider("Customer Rating", 1.0, 5.0, 4.2)
    surge = st.selectbox("Surge Pricing", [1.0, 1.2, 1.5, 2.0])
    weather_label = st.selectbox("Weather", weather_options)
    st.markdown("</div>", unsafe_allow_html=True)

pickup = location_map[pickup_label]
drop = location_map[drop_label]
day = day_map[day_label]
weather = weather_map[weather_label]

is_peak = 1 if (7 <= hour <= 10 or 17 <= hour <= 20) else 0
is_weekend = 1 if day_label in ["Saturday", "Sunday"] else 0

if distance <= 5:
    distance_type = 0
elif distance <= 15:
    distance_type = 1
else:
    distance_type = 2

st.markdown("---")

# ---------- Prediction ----------
if st.button("🔮 Predict Cancellation Risk"):
    features = np.array([[pickup, drop, hour, day, distance,
                          driver_rating, customer_rating, surge,
                          weather, is_peak, is_weekend, distance_type]])

    prediction = model.predict(features)[0]
    probability = model.predict_proba(features)[0][1] * 100

    # ---------- Gauge Meter ----------
    gauge = go.Figure(go.Indicator(
        mode="gauge+number",
        value=probability,
        title={'text': "Cancellation Risk (%)"},
        gauge={
            'axis': {'range': [0, 100]},
            'bar': {'color': "red"},
            'steps': [
                {'range': [0, 40], 'color': "green"},
                {'range': [40, 70], 'color': "orange"},
                {'range': [70, 100], 'color': "red"}
            ],
        }
    ))

    st.plotly_chart(gauge, use_container_width=True)

    # ---------- Result Text ----------
    if prediction == 1:
        st.error(f"⚠ High Cancellation Risk: {probability:.2f}%")
        st.warning("Suggested Action: Offer driver incentives or adjust surge pricing.")
    else:
        st.success(f"✅ Ride Likely to be Completed ({100 - probability:.2f}% confidence)")
        st.info("Ride conditions look stable. No immediate action required.")

    st.markdown("---")

    # ---------- Feature Importance ----------
    st.subheader(" Model Feature Importance")
    importance = pd.DataFrame({
        "Feature": model.feature_names_in_,
        "Importance": model.feature_importances_
    }).sort_values(by="Importance", ascending=True)

    fig, ax = plt.subplots()
    ax.barh(importance["Feature"], importance["Importance"])
    ax.set_title("Feature Importance (Random Forest)")
    st.pyplot(fig)

    st.caption("Prediction generated using trained Random Forest model.")
