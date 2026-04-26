import streamlit as st
import pandas as pd
import sys
import os

# Allow app.py to import from the src folder
sys.path.append(os.path.abspath('./src'))
from predict import make_prediction

st.set_page_config(page_title="Deep Learning Traffic Predictor", page_icon="🧠", layout="wide")

# Read dataset just to populate the dropdowns dynamically
@st.cache_data
def load_dropdown_data():
    df = pd.read_csv('data/urban_traffic_congestion_travel_time.csv')
    return {
        'zones': df['city_zone'].dropna().unique().tolist(),
        'roads': df['road_type'].dropna().unique().tolist(),
        'weather': df['weather_condition'].dropna().unique().tolist(),
        'accidents': df['accident_reported'].dropna().unique().tolist()
    }

options = load_dropdown_data()

st.title("🧠 Deep Learning Traffic & Travel Time Predictor")
st.markdown("Plan your commute intelligently using a Pro-Level Multi-Layer Perceptron (MLP) Neural Network.")
st.divider()

col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("📍 Route Details")
    zone = st.selectbox("City Zone", options['zones'])
    road = st.selectbox("Road Type", options['roads'])
    accident = st.radio("Accident Reported on Route?", options['accidents'])

with col2:
    st.subheader("🕒 Time & Weather")
    hour = st.slider("Time of Day (Hour: 0-23)", min_value=0, max_value=23, value=8)
    
    days = {0: 'Monday', 1: 'Tuesday', 2: 'Wednesday', 3: 'Thursday', 4: 'Friday', 5: 'Saturday', 6: 'Sunday'}
    day_name = st.selectbox("Day of the Week", list(days.values()))
    day_val = list(days.keys())[list(days.values()).index(day_name)]
    
    weather = st.selectbox("Weather Condition", options['weather'])

st.divider()
if st.button("🚀 Predict Travel Context", use_container_width=True):
    # Prepare data based on user input
    input_data = {
        'city_zone': zone,
        'road_type': road,
        'Hour_of_Day': hour,
        'Day_of_Week': day_val,
        'weather_condition': weather,
        'accident_reported': accident
    }
    
    with st.spinner("Neural Network analyzing traffic patterns..."):
        traffic_status, estimated_time = make_prediction(input_data)
        
    st.subheader("📊 Prediction Results")
    res_col1, res_col2 = st.columns(2)
    
    if traffic_status == 'Low':
        traffic_color = "🟢"
        msg = "Smooth sailing! No major delays expected."
    elif traffic_status == 'Medium':
        traffic_color = "🟡"
        msg = "Moderate traffic. Standard commute times apply."
    else:
        traffic_color = "🔴"
        msg = "Heavy congestion! Expect delays."

    with res_col1:
        st.info(f"**Estimated Travel Time**\n### ⏱️ {int(estimated_time)} minutes")
        
    with res_col2:
        st.warning(f"**Traffic Condition**\n### {traffic_color} {traffic_status}")
        st.caption(msg)
        
    st.divider()
    st.subheader("⚙️ Technical Architecture")
    st.markdown("""
    This prediction was generated live using two separate **Multi-Layer Perceptron (MLP)** models:
    * **Architecture:** 3 Hidden Layers (128 neurons ➔ 64 neurons ➔ 32 neurons)
    * **Activation Function:** ReLU (Rectified Linear Unit)
    * **Optimization:** Adam Optimizer
    * **Early Stopping:** Enabled (Monitors Validation Loss)
    """)