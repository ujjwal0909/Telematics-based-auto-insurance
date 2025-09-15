import os
import joblib
import streamlit as st
import numpy as np
import pandas as pd
import requests
import plotly.express as px

# -------------------------
# PAGE CONFIG
# -------------------------
st.set_page_config(
    page_title="🚗 Risk Prediction Dashboard",
    page_icon="🚦",
    layout="wide"
)

# -------------------------
# DIRECTORIES
# -------------------------
MODEL_DIR = "Models"

# -------------------------
# LOAD MODELS
# -------------------------
@st.cache_resource
def load_models():
    rf = joblib.load(os.path.join(MODEL_DIR, "risk_model_random_forest_new.pkl"))
    xgb = joblib.load(os.path.join(MODEL_DIR, "risk_model_xgboost_new.pkl"))
    nn = joblib.load(os.path.join(MODEL_DIR, "risk_model_neural_network_new.pkl"))
    scaler = joblib.load(os.path.join(MODEL_DIR, "scaler_standard_new.pkl"))
    feature_names = joblib.load(os.path.join(MODEL_DIR, "feature_names.pkl"))
    label_encoder = joblib.load(os.path.join(MODEL_DIR, "label_encoder_y.pkl"))
    return rf, xgb, nn, scaler, feature_names, label_encoder

rf_model, xgb_model, nn_model, scaler, feature_names, label_encoder = load_models()

# -------------------------
# HEADER
# -------------------------
st.markdown(
    """
    <div style="text-align: center; padding: 20px; background: linear-gradient(90deg, #667eea, #764ba2); border-radius: 10px;">
        <h1 style="color: white;">🚦 Risk Prediction Dashboard</h1>
        <p style="color: #e0e0e0; font-size: 18px;">Predict driver risk using trained ML models and external data sources</p>
    </div>
    """,
    unsafe_allow_html=True
)

st.markdown("---")

# -------------------------
# SIDEBAR
# -------------------------
st.sidebar.header("⚙️ Input Features")

# Generate input fields dynamically
user_input = {}
for feature in feature_names:
    user_input[feature] = st.sidebar.number_input(
        f"{feature}", value=0.0, step=0.1, format="%.2f"
    )

input_df = pd.DataFrame([user_input])

# -------------------------
# SCALING
# -------------------------
X_scaled = scaler.transform(input_df)

# -------------------------
# MODEL PREDICTIONS
# -------------------------
rf_pred = rf_model.predict(X_scaled)[0]
xgb_pred = xgb_model.predict(X_scaled)[0]
nn_pred = nn_model.predict(X_scaled)[0]

rf_label = label_encoder.inverse_transform([rf_pred])[0]
xgb_label = label_encoder.inverse_transform([xgb_pred])[0]
nn_label = label_encoder.inverse_transform([nn_pred])[0]

# -------------------------
# DISPLAY PREDICTIONS
# -------------------------
col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Random Forest", rf_label)

with col2:
    st.metric("XGBoost", xgb_label)

with col3:
    st.metric("Neural Network", nn_label)

st.markdown("---")

# -------------------------
# API INTEGRATION (Optional)
# -------------------------
st.subheader("🌐 External Data (Dallas Open Data API)")

api_url = "https://www.dallasopendata.com/resource/tqs9-xfzb.json?$limit=50"
try:
    response = requests.get(api_url, timeout=10)
    response.raise_for_status()
    api_data = pd.DataFrame(response.json())
    if not api_data.empty:
        st.success("✅ Connected to Dallas Open Data API")
        st.write("Showing a preview of traffic safety data:")
        st.dataframe(api_data.head())
        if "location" in api_data.columns:
            fig = px.histogram(api_data, x="location", title="Incidents by Location")
            st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning("⚠️ No data returned from API.")
except Exception as e:
    st.error(f"Failed to load API data: {e}")

# -------------------------
# FOOTER
# -------------------------
st.markdown(
    """
    <div style="text-align: center; margin-top: 30px; font-size: 14px; color: gray;">
        🚗 Built with <b>Streamlit</b> | Powered by your trained ML models + Dallas Open Data API
    </div>
    """,
    unsafe_allow_html=True
)
