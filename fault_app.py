import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.metrics import accuracy_score, precision_score, recall_score

# 1. Application Title and Overview
st.title("⚙️ AI Fault Detection System")
st.write("Detect system anomalies and potential machine failures from operational sensor data using Machine Learning.")

# 2. Generate Sample Operational Sensor Data (Temperature, Vibration, Pressure)
@st.cache_data
def generate_operational_data():
    np.random.seed(42)
    # Normal operational readings (190 rows)
    normal_temp = np.random.normal(65, 5, 190)
    normal_vibration = np.random.normal(2.0, 0.3, 190)
    normal_pressure = np.random.normal(100, 4, 190)
    normal_labels = np.zeros(190)  # 0 = Normal

    # Faulty / Abnormal readings (10 rows)
    fault_temp = np.random.normal(95, 8, 10)
    fault_vibration = np.random.normal(5.5, 0.8, 10)
    fault_pressure = np.random.normal(135, 10, 10)
    fault_labels = np.ones(10)     # 1 = Fault

    df = pd.DataFrame({
        "Temperature_C": np.concatenate([normal_temp, fault_temp]),
        "Vibration_mm_s": np.concatenate([normal_vibration, fault_vibration]),
        "Pressure_PSI": np.concatenate([normal_pressure, fault_pressure]),
        "Actual_Fault": np.concatenate([normal_labels, fault_labels]).astype(int)
    })
    return df.sample(frac=1, random_state=42).reset_index(drop=True)

# 3. Data Input Option: Use Built-in Sample Dataset or Upload CSV
option = st.radio("Select Data Source:", ("Use Built-in Operational Sensor Dataset", "Upload Custom CSV File"))

if option == "Use Built-in Operational Sensor Dataset":
    df = generate_operational_data()
else:
    uploaded_file = st.file_uploader("Upload Operational CSV (Columns: Temperature_C, Vibration_mm_s, Pressure_PSI)", type=["csv"])
    if uploaded_file:
        df = pd.read_csv(uploaded_file)
    else:
        st.info("Please upload a CSV file or switch to the built-in dataset.")
        st.stop()

st.subheader("📊 Operational Sensor Data Preview")
st.dataframe(df.head(10))

# 4. Train Isolation Forest Model (Anomaly Detection) on Button Click
if st.button("Run Fault Detection & Evaluate Model"):
    features = df[["Temperature_C", "Vibration_mm_s", "Pressure_PSI"]]
    
    # Isolation Forest predicts -1 for anomaly (Fault) and 1 for normal
    model = IsolationForest(contamination=0.05, random_state=42)
    predictions = model.fit_predict(features)
    
    # Convert predictions: -1 -> 1 (Fault), 1 -> 0 (Normal)
    df["Predicted_Fault"] = np.where(predictions == -1, 1, 0)
    
    # 5. Model Evaluation Metrics (Matches Resume Bullet Points)
    if "Actual_Fault" in df.columns:
        acc = round(accuracy_score(df["Actual_Fault"], df["Predicted_Fault"]) * 100, 2)
        prec = round(precision_score(df["Actual_Fault"], df["Predicted_Fault"]) * 100, 2)
        rec = round(recall_score(df["Actual_Fault"], df["Predicted_Fault"]) * 100, 2)
        
        st.subheader("📈 Model Evaluation Metrics")
        col1, col2, col3 = st.columns(3)
        col1.metric("Accuracy", f"{acc}%")
        col2.metric("Precision", f"{prec}%")
        col3.metric("Recall", f"{rec}%")

    # 6. Display Detected Faults
    detected_faults = df[df["Predicted_Fault"] == 1]
    st.subheader(f"🚨 Detected Anomalies / Faults ({len(detected_faults)} found)")
    st.dataframe(detected_faults)
