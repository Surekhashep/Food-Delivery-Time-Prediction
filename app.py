import streamlit as st
import pandas as pd
import joblib

# Set Page Config
st.set_page_config(
    page_title="Food Delivery Time Predictor",
    page_icon="🍔",
    layout="centered"
)

# Load the saved model pipeline using st.cache_resource to prevent re-loading on each interaction
@st.cache_resource
def load_model():
    return joblib.load('food_delivery_model.joblib')

try:
    model = load_model()
except FileNotFoundError:
    st.error("Error: 'food_delivery_model.joblib' file not found. Please run the training script (`train.py`) first to generate the model file.")
    st.stop()

# Title and App Description
st.title("🍔 Food Delivery Time Prediction Dashboard")
st.write("""
This interactive web app predicts the estimated time required for a food delivery order based on live order parameters like distance, weather conditions, traffic layers, and delivery partner profiles.
""")

st.markdown("---")

# User Inputs Form / Layout
st.subheader("🔧 Enter Order Parameters")

col1, col2 = st.columns(2)

with col1:
    distance = st.slider("🌐 Distance to Destination (km)", min_value=0.5, max_value=20.0, value=10.0, step=0.1)
    prep_time = st.slider("🍳 Food Preparation Time (minutes)", min_value=5, max_value=30, value=15, step=1)
    courier_exp = st.slider("🚴 Courier Experience (years)", min_value=0, max_value=10, value=4, step=1)

with col2:
    weather = st.selectbox("🌤️ Weather Condition", options=['Clear', 'Windy', 'Foggy', 'Rainy', 'Snowy'])
    traffic = st.selectbox("🚦 Traffic Level", options=['Low', 'Medium', 'High'])
    time_of_day = st.selectbox("⏰ Time of Day", options=['Morning', 'Afternoon', 'Evening', 'Night'])
    vehicle = st.selectbox("🛵 Vehicle Type", options=['Scooter', 'Bike', 'Car'])

# Trigger Prediction
st.markdown("###")
if st.button("🔮 Estimate Delivery Time", type="primary", use_container_width=True):
    
    # Structure inputs into a single row DataFrame matching training feature structure
    input_data = pd.DataFrame([{
        'Distance_km': distance,
        'Weather': weather,
        'Traffic_Level': traffic,
        'Time_of_Day': time_of_day,
        'Vehicle_Type': vehicle,
        'Preparation_Time_min': prep_time,
        'Courier_Experience_yrs': float(courier_exp)
    }])
    
    # Run the model pipeline prediction
    prediction = model.predict(input_data)[0]
    
    # Display the result to user
    st.success(f"### 🎉 Estimated Delivery Time: **{prediction:.1f} minutes**")
    
    # Informative Breakdown UI
    st.info(f"""
    **Quick Breakdown Summary:**
    - Travel distance is **{distance} km** with a **{traffic}** traffic profile under **{weather}** weather conditions.
    - Kitchen prep adds an estimated **{prep_time} mins**, handled by a delivery partner with **{courier_exp} years** of experience driving a **{vehicle}**.
    """)