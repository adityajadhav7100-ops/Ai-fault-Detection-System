# ⚙️ AI Fault Detection System

An AI-powered predictive maintenance and anomaly detection system built with Python, Streamlit, and Scikit-Learn to identify potential machine or system faults from operational sensor data.

## 🚀 Key Features
- Analyzes multi-sensor operational logs (**Temperature, Vibration, Pressure**).
- Uses **Isolation Forest** (unsupervised anomaly detection) to detect abnormal spikes and outliers.
- Evaluates model reliability using **Accuracy, Precision, and Recall** metrics.
- Supports both built-in synthetic sensor data and custom CSV uploads.

## 🛠️ Tech Stack
- **Frontend:** Streamlit
- **Language:** Python
- **Machine Learning & Data:** Scikit-Learn, Pandas, NumPy

## ▶️ How to Run Locally
1. Install dependencies: `pip install -r requirements.txt`
2. Run the app: `streamlit run fault_app.py`
