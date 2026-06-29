# 🏥 CardioShield AI — Health Analytics & Disease Risk Prediction Dashboard

An interactive, end-to-end clinical data science project that analyzes patient health profiles, performs cardiovascular risk prediction using machine learning, and presents findings through a premium Streamlit dashboard.

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-1.35+-FF4B4B?logo=streamlit)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.2+-F7931E?logo=scikit-learn)

---

## 📌 Project Overview

This project demonstrates applied data science in the **healthcare domain** through:

1. **Synthetic Clinical Data Generation** — 5,000 patient records with realistic medical correlations (age ↔ blood pressure, BMI ↔ cholesterol, smoking ↔ cardiovascular risk).
2. **Machine Learning Classification** — Random Forest Classifier pipeline to predict heart disease risk from clinical indicators.
3. **Interactive Dashboard** — Streamlit-based UI with cohort analytics, a real-time patient risk calculator, and model explainability panels.

---

## 🚀 Features

### 📈 Cohort Insights
- KPI cards: patient count, disease prevalence, average age, average BMI
- BMI category vs. heart disease prevalence bar chart
- Age vs. Systolic BP scatter plot (color-coded by risk)
- Cholesterol distribution box plots by outcome
- Smoking status grouped bar chart
- Sidebar filters: age range, gender, smoking status

### 🩺 Patient Risk Calculator
- Form inputs for 9 clinical parameters
- Real-time prediction via trained Random Forest model
- Visual risk gauge (0–100%) with color-coded zones
- Automated clinical guidance (hypertension flags, cholesterol alerts, lifestyle tips)

### ⚙️ Predictive AI Metrics
- Feature importance bar chart
- ROC curve with AUC annotation
- Confusion matrix heatmap
- Full classification report (Precision, Recall, F1-Score)

---

## 🛠️ Tech Stack

| Tool | Purpose |
|------|---------|
| **Python** | Core language |
| **Pandas / NumPy** | Data manipulation |
| **scikit-learn** | ML pipeline (Random Forest, StandardScaler, OneHotEncoder) |
| **Plotly** | Interactive visualizations |
| **Streamlit** | Web dashboard framework |

---

## 📂 Project Structure

```
Real-world Data Project/
├── app.py                      # Streamlit dashboard (main entry point)
├── clinical_engine.py          # ML pipeline: training, evaluation, prediction
├── patient_data_generator.py   # Synthetic clinical dataset generator
├── requirements.txt            # Python dependencies
├── .gitignore
├── data/                       # Auto-generated patient CSV (not tracked)
│   └── patient_records.csv
└── models/                     # Trained model artifacts (not tracked)
    ├── clinical_model.joblib
    └── model_metrics.joblib
```

---

## ⚡ Quick Start

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/Real-world-Data-Project.git
cd Real-world-Data-Project

# 2. Install dependencies
pip install -r requirements.txt

# 3. Generate synthetic patient dataset
python patient_data_generator.py

# 4. Train the ML model
python clinical_engine.py

# 5. Launch the dashboard
python -m streamlit run app.py
```

The app will open at **http://localhost:8501**.

---

## 📊 Dataset Details

| Feature | Description |
|---------|-------------|
| Age | Patient age (18–90) |
| Gender | Male / Female |
| BMI | Body Mass Index (15–50) |
| Systolic_BP | Systolic blood pressure (90–190 mmHg) |
| Diastolic_BP | Diastolic blood pressure (55–115 mmHg) |
| Cholesterol | Serum cholesterol (120–320 mg/dL) |
| Fasting_Blood_Sugar | Fasting glucose (70–260 mg/dL) |
| Smoking_Status | Never / Former / Active |
| Physical_Activity_Min_Per_Week | Weekly exercise minutes |
| **Heart_Disease_Risk** | **Target** (0 = Low Risk, 1 = High Risk) |

---

## 📜 License

This project is for educational and demonstration purposes.
