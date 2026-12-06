import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt

st.set_page_config(page_title="Machine Failure Early Warning", layout="wide")

@st.cache_resource
def load_model():
    return joblib.load('models/best_pipeline.joblib')

try:
    pipeline = load_model()
except Exception:
    st.error("Model file not found! Please run the notebook first to generate 'models/best_pipeline.joblib'.")
    st.stop()

st.title("⚙️ Machine Failure Early Warning System")
st.markdown("Predict industrial machine failure risk from real-time sensor readings with **Explainable AI (SHAP)**.")

st.sidebar.header("Sensor Readings Input")

machine_type = st.sidebar.selectbox("Machine Quality Type", options=["L", "M", "H"], help="L: Low, M: Medium, H: High")
air_temp = st.sidebar.number_input("Air Temperature [K]", min_value=290.0, max_value=310.0, value=300.0, step=0.1)
process_temp = st.sidebar.number_input("Process Temperature [K]", min_value=300.0, max_value=320.0, value=310.0, step=0.1)
rot_speed = st.sidebar.number_input("Rotational Speed [rpm]", min_value=1000, max_value=3000, value=1500, step=10)
torque = st.sidebar.number_input("Torque [Nm]", min_value=3.0, max_value=80.0, value=40.0, step=0.5)
tool_wear = st.sidebar.number_input("Tool Wear [min]", min_value=0, max_value=300, value=100, step=5)

if process_temp < air_temp:
    st.sidebar.warning("⚠️ Process temperature is usually higher than air temperature.")

if st.sidebar.button("Predict Failure Risk", type="primary"):
    temp_diff = process_temp - air_temp
    power = torque * rot_speed
    
    input_df = pd.DataFrame([{
        'Type': machine_type,
        'Air_temperature_K': air_temp,
        'Process_temperature_K': process_temp,
        'Rotational_speed_rpm': rot_speed,
        'Torque_Nm': torque,
        'Tool_wear_min': tool_wear,
        'Temp_diff': temp_diff,
        'Power': power
    }])
    
    pred_class = pipeline.predict(input_df)[0]
    pred_prob = pipeline.predict_proba(input_df)[0][1]
    
    col1, col2 = st.columns([1, 1.5])
    
    with col1:
        st.subheader("Prediction Result")
        if pred_class == 1:
            st.error("🚨 **HIGH RISK: Machine Failure Likely!**")
        else:
            st.success("✅ **NORMAL: Machine Operating Safely**")
            
        st.metric(label="Failure Risk Score (Probability)", value=f"{pred_prob * 100:.2f}%")
        st.caption("Disclaimer: Decision-support prototype. Verify critical alerts with maintenance engineers.")
        
        st.markdown("**Engineered Sensor Indicators:**")
        st.write(f"- Temperature Difference: `{temp_diff:.2f} K`")
        st.write(f"- Mechanical Power Proxy: `{power:,.0f} Nm·rpm`")

    with col2:
        st.subheader("Why did the model make this prediction? (SHAP)")
        preprocessor = pipeline.named_steps['preprocessor']
        model = pipeline.named_steps['classifier']
        
        transformed_input = preprocessor.transform(input_df)
        feature_names = preprocessor.get_feature_names_out()
        transformed_df = pd.DataFrame(transformed_input, columns=feature_names)
        
        explainer = shap.TreeExplainer(model)
        shap_val = explainer(transformed_df)
        
        fig, ax = plt.subplots(figsize=(8, 4))
        shap.plots.waterfall(shap_val[0], show=False)
        st.pyplot(fig)