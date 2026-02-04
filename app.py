
import streamlit as st
import requests
import json
import pandas as pd
import pickle
import time
from io import BytesIO

import os

# Configuration
API_URL = os.environ.get("API_URL", "https://model-pred-backend-3.onrender.com/")

st.set_page_config(
    page_title="MFPS Dashboard",
    page_icon="🛡️",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
    .reportview-container {
        background: #f0f2f6;
    }
    .main-header {
        font-family: 'Helvetica Neue', Helvetica, Arial, sans-serif;
        color: #333;
    }
    .metric-card {
        background-color: white;
        padding: 20px;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)

# Helper functions
def check_api_status():
    try:
        response = requests.get(f"{API_URL}/")
        return response.status_code == 200
    except:
        return False

def visualize_results(data):
    pred = data['prediction']
    explanation = data['explanation']
    
    # 1. Top Metrics Row
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Failure Probability", f"{pred['failure_probability']:.2%}")
    
    with col2:
        risk_color = "red" if pred['risk_level'] == "FAILURE LIKELY" else "orange" if pred['risk_level'] == "MONITOR" else "green"
        st.markdown(f"<h3 style='color:{risk_color}; text-align: center;'>{pred['risk_level']}</h3>", unsafe_allow_html=True)
        st.caption("Risk Level")
        
    with col3:
        st.metric("Action", pred['action'])

    st.divider()

    # 2. Recommendation
    st.info(f"💡 Recommendation: **{pred['recommendation']}**")

    # 3. Feature Importance Chart
    st.subheader("🏁 Top Risk Factors")
    
    df_exp = pd.DataFrame(explanation)
    # Sort for bar chart (altair/streamlit likes dataframes)
    df_exp = df_exp.sort_values('weight', ascending=False)
    
    st.bar_chart(df_exp.set_index('feature')['weight'])
    
    with st.expander("🔍 View Detailed Factors"):
        st.dataframe(df_exp)

    # 4. Raw Features
    with st.expander("📊 Extracted Meta-Features"):
        st.json(pred['features'])


# --- MAIN APP ---

st.title("🛡️ Model Failure Prediction System")
st.markdown("### AI-Based Pre-Deployment Validation")

# Sidebar
with st.sidebar:
    st.header("Status")
    if check_api_status():
        st.success("Backend API: Online 🟢")
    else:
        st.error("Backend API: Offline 🔴")
        st.warning("Please run: `uvicorn api:app --reload`")
        
    st.header("About")
    st.info("""
    MFPS analyzes trained ML models to predict failure risks *before* deployment.
    
    It uses 17 meta-features including:
    - Train-Test Gap
    - Confidence Variance
    - Drift Scores
    - Noise Stability
    """)

# Tabs
tab1, tab2, tab3 = st.tabs(["🎲 Simulation Mode", "🔒 Secure Analysis", "🛠️ Debug"])

# TAB 1: SIMULATION
with tab1:
    st.header("Test Synthetic Scenarios")
    st.write("Generate and analyze synthetic models to see how the system behaves.")
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        model_type = st.selectbox(
            "Select Scenario",
            ["HEALTHY", "OVERFIT", "UNDERFIT", "DRIFT", "IMBALANCED", "NOISY"]
        )
        
        if st.button("Run Simulation", type="primary"):
            with st.spinner("Generating and analyzing model..."):
                try:
                    response = requests.post(f"{API_URL}/predict/simulation", json={"model_type": model_type})
                    if response.status_code == 200:
                        data = response.json()
                        st.session_state['sim_result'] = data
                    else:
                        st.error(f"Error: {response.text}")
                except Exception as e:
                    st.error(f"Connection failed: {str(e)}")

    with col2:
        if 'sim_result' in st.session_state:
            st.markdown(f"#### Analysis for: `{st.session_state['sim_result']['model_type']}`")
            visualize_results(st.session_state['sim_result'])

# TAB 2: SECURE ANALYSIS (Dataless)
with tab2:
    st.header("🔒 Secure Analysis (Dataless)")
    st.write("Analyze model health using raw performance metrics. This is the **most secure** method as it does not require uploading binary files.")
    
    with st.form("secure_analysis_form"):
        st.subheader("Enter Model Metrics")
        
        col1, col2 = st.columns(2)
        
        with col1:
            train_acc = st.slider("Train Accuracy", 0.0, 1.0, 0.85, key="sec_train")
            test_acc = st.slider("Test Accuracy", 0.0, 1.0, 0.78, key="sec_test")
            conf_var = st.slider("Confidence Variance", 0.0, 0.5, 0.05, key="sec_conf")
            drift_score = st.slider("Feature Drift Score", 0.0, 5.0, 0.1, key="sec_drift")
            prediction_drift = st.slider("Prediction Drift", 0.0, 1.0, 0.02, key="sec_pred_drift")
        
        with col2:
            noise_rob = st.slider("Noise Robustness Drop", 0.0, 0.5, 0.01, key="sec_noise")
            cv_std = st.slider("CV Stability (Std)", 0.0, 0.2, 0.02, key="sec_cv")
            brier = st.slider("Brier Score", 0.0, 1.0, 0.1, key="sec_brier")
            overconf = st.slider("Overconfidence Rate", 0.0, 1.0, 0.1, key="sec_overconf")
            entropy_val = st.slider("Prediction Entropy", 0.0, 1.0, 0.3, key="sec_entropy")

        submit = st.form_submit_button("Analyze Metrics", type="primary")
        
        if submit:
            feature_data = {
                'train_test_gap': abs(train_acc - test_acc),
                'test_accuracy': test_acc,
                'train_accuracy': train_acc,
                'precision_recall_gap': 0.05,
                'mean_confidence': 0.7,
                'confidence_variance': conf_var,
                'confidence_std': conf_var**0.5,
                'prediction_entropy': entropy_val,
                'overconfidence_rate': overconf,
                'feature_drift_score': drift_score,
                'prediction_drift': prediction_drift,
                'ks_statistic': 0.05,
                'noise_robustness': noise_rob,
                'cv_std': cv_std,
                'cv_mean': train_acc,
                'brier_score': brier,
                'log_loss': 0.4
            }
            
            with st.spinner("Analyzing data..."):
                try:
                    response = requests.post(f"{API_URL}/predict/data", json=feature_data)
                    if response.status_code == 200:
                        st.session_state['secure_result'] = response.json()
                    else:
                        st.error(f"Error: {response.text}")
                except Exception as e:
                    st.error(f"Connection failed: {str(e)}")

    if 'secure_result' in st.session_state:
        st.divider()
        st.success("Analysis Complete (Secure Mode)")
        visualize_results(st.session_state['secure_result'])

# TAB 3: DEBUG
with tab3:
    st.header("Debug Connection")
    st.write("Test the connection to the Secure Analysis API using dummy metrics.")
    
    if st.button("Run Connection Test", type="secondary"):
        try:
            st.info("Preparing dummy metrics...")
            dummy_data = {
                'train_test_gap': 0.1,
                'test_accuracy': 0.8,
                'train_accuracy': 0.9,
                'precision_recall_gap': 0.05,
                'mean_confidence': 0.85,
                'confidence_variance': 0.05,
                'confidence_std': 0.22,
                'prediction_entropy': 0.3,
                'overconfidence_rate': 0.1,
                'feature_drift_score': 0.0,
                'prediction_drift': 0.0,
                'ks_statistic': 0.0,
                'noise_robustness': 0.02,
                'cv_std': 0.01,
                'cv_mean': 0.89,
                'brier_score': 0.1,
                'log_loss': 0.3
            }
            
            st.info(f"Sending JSON payload to `/predict/data`...")
            response = requests.post(f"{API_URL}/predict/data", json=dummy_data)
            
            if response.status_code == 200:
                st.success("✅ Connection Successful! API processed the secure data.")
                st.json(response.json())
            else:
                st.error(f"❌ Connection Failed. Status: {response.status_code}")
                st.text(response.text)
                
        except Exception as e:
            st.error(f"Debug test failed: {e}")
