import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import os
import joblib
from clinical_engine import ClinicalPredictiveModel

# 1. Page Configuration
st.set_page_config(
    page_title="CardioShield AI - Clinical Risk Analytics",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 2. Custom CSS for Visual Excellence
st.markdown("""
<style>
    /* Styling headers and fonts */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    
    /* Elegant Title and Hero Banner */
    .hero-container {
        background: linear-gradient(135deg, #0e1e38 0%, #1e3a8a 100%);
        padding: 2.5rem;
        border-radius: 16px;
        margin-bottom: 2rem;
        color: #f8fafc;
        box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.1), 0 4px 6px -2px rgba(0, 0, 0, 0.05);
    }
    .hero-title {
        font-size: 2.5rem;
        font-weight: 700;
        margin-bottom: 0.5rem;
        background: linear-gradient(90deg, #60a5fa, #34d399);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .hero-subtitle {
        font-size: 1.1rem;
        color: #cbd5e1;
        font-weight: 300;
    }
    
    /* Modern Custom Metric Cards */
    .metric-card {
        background-color: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 1.5rem;
        text-align: center;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05);
        transition: transform 0.2s, box-shadow 0.2s;
    }
    .metric-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.05);
    }
    .metric-val {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1e3a8a;
    }
    .metric-label {
        font-size: 0.9rem;
        color: #64748b;
        font-weight: 600;
        text-transform: uppercase;
        margin-bottom: 0.25rem;
    }
    
    /* Prediction Badges */
    .badge-high-risk {
        background-color: #fef2f2;
        color: #dc2626;
        border: 1px solid #fee2e2;
        padding: 0.75rem 1.5rem;
        border-radius: 50px;
        font-weight: 700;
        font-size: 1.2rem;
        text-align: center;
        display: inline-block;
    }
    .badge-low-risk {
        background-color: #ecfdf5;
        color: #059669;
        border: 1px solid #d1fae5;
        padding: 0.75rem 1.5rem;
        border-radius: 50px;
        font-weight: 700;
        font-size: 1.2rem;
        text-align: center;
        display: inline-block;
    }
</style>
""", unsafe_allow_html=True)

# 3. Load Data & Models
@st.cache_data
def get_data():
    if not os.path.exists("data/patient_records.csv"):
        # Automatically generate if not present
        from patient_data_generator import generate_patient_dataset
        generate_patient_dataset()
    return pd.read_csv("data/patient_records.csv")

try:
    df = get_data()
    # Initialize modeling engine
    model_engine = ClinicalPredictiveModel()
    # Ensure trained model exists
    if not os.path.exists("models/clinical_model.joblib"):
        with st.spinner("Training predictive models. Please wait..."):
            model_engine.build_and_train_pipeline()
    metrics = joblib.load("models/model_metrics.joblib")
except Exception as e:
    st.error(f"Error loading model or data: {e}")
    st.stop()

# 4. Hero Section
st.markdown("""
<div class="hero-container">
    <div class="hero-title">🏥 CardioShield AI</div>
    <div class="hero-subtitle">Interactive Cardiovascular Risk Analysis & Clinical Predictive Diagnostics Platform</div>
</div>
""", unsafe_allow_html=True)

# 5. Sidebar Filters
st.sidebar.image("https://img.icons8.com/color/96/medical-heart.png", width=80)
st.sidebar.markdown("### Cohort Navigation & Filters")
st.sidebar.info("Select criteria to filter the cohort statistics in the Insights tab.")

# Age Slider
min_age, max_age = int(df["Age"].min()), int(df["Age"].max())
age_filter = st.sidebar.slider("Patient Age Range", min_age, max_age, (min_age, max_age))

# Gender Select
gender_filter = st.sidebar.multiselect("Gender", df["Gender"].unique(), default=list(df["Gender"].unique()))

# Smoking Status
smoking_filter = st.sidebar.multiselect("Smoking Status", df["Smoking_Status"].unique(), default=list(df["Smoking_Status"].unique()))

# Apply filters to a copy of dataframe for visualization
filtered_df = df[
    (df["Age"] >= age_filter[0]) & 
    (df["Age"] <= age_filter[1]) & 
    (df["Gender"].isin(gender_filter)) & 
    (df["Smoking_Status"].isin(smoking_filter))
]

# Tabs Configuration
tab_insights, tab_calculator, tab_model = st.tabs([
    "📈 Cohort Insights", 
    "🩺 Patient Risk Calculator", 
    "⚙️ Predictive AI Metrics"
])

# ================= TAB 1: COHORT INSIGHTS =================
with tab_insights:
    st.markdown("### Cohort Overview")
    
    # KPIs Row
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Filtered Patient Count</div>
            <div class="metric-val">{len(filtered_df):,}</div>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        prevalence = (filtered_df["Heart_Disease_Risk"].mean() * 100) if len(filtered_df) > 0 else 0
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Disease Prevalence</div>
            <div class="metric-val">{prevalence:.1f}%</div>
        </div>
        """, unsafe_allow_html=True)
    with col3:
        avg_age = filtered_df["Age"].mean() if len(filtered_df) > 0 else 0
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Average Patient Age</div>
            <div class="metric-val">{avg_age:.1f} yrs</div>
        </div>
        """, unsafe_allow_html=True)
    with col4:
        avg_bmi = filtered_df["BMI"].mean() if len(filtered_df) > 0 else 0
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Average Patient BMI</div>
            <div class="metric-val">{avg_bmi:.1f}</div>
        </div>
        """, unsafe_allow_html=True)
        
    st.markdown("---")
    
    # Graphs Row 1
    g_col1, g_col2 = st.columns(2)
    
    with g_col1:
        st.markdown("#### Cardiovascular Risk by BMI Category & Age")
        # Define BMI status
        filtered_df = filtered_df.copy()
        filtered_df["BMI_Category"] = pd.cut(
            filtered_df["BMI"],
            bins=[0, 18.5, 24.9, 29.9, 100],
            labels=["Underweight", "Normal", "Overweight", "Obese"]
        )
        
        bmi_risk = filtered_df.groupby("BMI_Category", observed=False)["Heart_Disease_Risk"].mean().reset_index()
        bmi_risk["Heart_Disease_Risk"] *= 100
        
        fig_bmi = px.bar(
            bmi_risk,
            x="BMI_Category",
            y="Heart_Disease_Risk",
            color="BMI_Category",
            color_discrete_sequence=px.colors.qualitative.Prism,
            labels={"Heart_Disease_Risk": "Heart Disease Prevalence (%)", "BMI_Category": "BMI Category"},
            title="Heart Disease Prevalence by Weight Class"
        )
        fig_bmi.update_layout(template="plotly_white")
        st.plotly_chart(fig_bmi, use_container_width=True)

    with g_col2:
        st.markdown("#### Age & Systolic BP Scatter vs. Risk")
        fig_scatter = px.scatter(
            filtered_df,
            x="Age",
            y="Systolic_BP",
            color=filtered_df["Heart_Disease_Risk"].map({0: "Low Risk Profile", 1: "High Risk/Diagnosed"}),
            color_discrete_map={"Low Risk Profile": "#10b981", "High Risk/Diagnosed": "#ef4444"},
            opacity=0.6,
            labels={"Systolic_BP": "Systolic Blood Pressure (mmHg)"},
            title="Blood Pressure vs. Age Distribution"
        )
        fig_scatter.update_layout(template="plotly_white")
        st.plotly_chart(fig_scatter, use_container_width=True)

    # Graphs Row 2
    g_col3, g_col4 = st.columns(2)
    with g_col3:
        st.markdown("#### Cholesterol Levels & Cardiovascular Outcome")
        fig_box = px.box(
            filtered_df,
            x=filtered_df["Heart_Disease_Risk"].map({0: "Low Risk Profile", 1: "High Risk/Diagnosed"}),
            y="Cholesterol",
            color="Heart_Disease_Risk",
            color_discrete_sequence=["#10b981", "#ef4444"],
            labels={"y": "Serum Cholesterol (mg/dL)", "x": "Outcome Class"},
            title="Serum Cholesterol Range Breakdown"
        )
        fig_box.update_layout(template="plotly_white", showlegend=False)
        st.plotly_chart(fig_box, use_container_width=True)

    with g_col4:
        st.markdown("#### Patient Lifestyle & Habit Breakdown")
        smoking_counts = filtered_df.groupby(["Smoking_Status", "Heart_Disease_Risk"]).size().reset_index(name="Count")
        smoking_counts["Risk Class"] = smoking_counts["Heart_Disease_Risk"].map({0: "Low Risk", 1: "High Risk"})
        
        fig_smoke = px.bar(
            smoking_counts,
            x="Smoking_Status",
            y="Count",
            color="Risk Class",
            barmode="group",
            color_discrete_map={"Low Risk": "#34d399", "High Risk": "#f87171"},
            title="Cardiovascular Outcomes across Smoking Categories"
        )
        fig_smoke.update_layout(template="plotly_white")
        st.plotly_chart(fig_smoke, use_container_width=True)


# ================= TAB 2: PATIENT RISK CALCULATOR =================
with tab_calculator:
    st.markdown("### Clinical Predictor App")
    st.write("Input patient laboratory metrics and demographics to run the CardioShield AI diagnostic assessment model.")
    
    with st.form("risk_form"):
        f_col1, f_col2, f_col3 = st.columns(3)
        
        with f_col1:
            input_age = st.slider("Patient Age", 18, 95, 50)
            input_gender = st.selectbox("Gender", ["Male", "Female"])
            input_bmi = st.number_input("BMI (Body Mass Index)", min_value=12.0, max_value=55.0, value=25.5, step=0.1)
            
        with f_col2:
            input_sbp = st.slider("Systolic Blood Pressure (mmHg)", 80, 200, 120)
            input_dbp = st.slider("Diastolic Blood Pressure (mmHg)", 50, 120, 80)
            input_chol = st.number_input("Serum Cholesterol (mg/dL)", min_value=100, max_value=350, value=195)
            
        with f_col3:
            input_fbs = st.number_input("Fasting Blood Sugar (mg/dL)", min_value=60, max_value=300, value=95)
            input_smoking = st.selectbox("Smoking Status", ["Never", "Former", "Active"])
            input_activity = st.slider("Physical Activity (Minutes/Week)", 0, 900, 150)
            
        submit_btn = st.form_submit_button("Run Risk Prediction Model")
        
    if submit_btn:
        # Create input dataframe
        input_data = pd.DataFrame([{
            "Age": input_age,
            "Gender": input_gender,
            "BMI": input_bmi,
            "Systolic_BP": input_sbp,
            "Diastolic_BP": input_dbp,
            "Cholesterol": input_chol,
            "Fasting_Blood_Sugar": input_fbs,
            "Smoking_Status": input_smoking,
            "Physical_Activity_Min_Per_Week": input_activity
        }])
        
        # Predict
        res = model_engine.predict_risk(input_data)
        prob = res["risk_probability"]
        classification = res["risk_classification"]
        
        # Results columns
        res_col1, res_col2 = st.columns([1, 1])
        
        with res_col1:
            st.markdown("#### Diagnostic Evaluation Output")
            # Badge
            if classification == "High Risk":
                st.markdown('<div class="badge-high-risk">⚠️ HIGH RISK DETECTED</div>', unsafe_allow_html=True)
            else:
                st.markdown('<div class="badge-low-risk">✓ LOW RISK PROFILE</div>', unsafe_allow_html=True)
                
            # Gauge chart
            fig_gauge = go.Figure(go.Indicator(
                mode = "gauge+number",
                value = prob * 100,
                domain = {'x': [0, 1], 'y': [0, 1]},
                title = {'text': "Calculated Risk Score (%)", 'font': {'size': 18}},
                gauge = {
                    'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "darkblue"},
                    'bar': {'color': "#1e3a8a"},
                    'bgcolor': "white",
                    'borderwidth': 2,
                    'bordercolor': "gray",
                    'steps': [
                        {'range': [0, 30], 'color': '#d1fae5'},
                        {'range': [30, 60], 'color': '#fef3c7'},
                        {'range': [60, 100], 'color': '#fee2e2'}
                    ],
                    'threshold': {
                        'line': {'color': "red", 'width': 4},
                        'thickness': 0.75,
                        'value': 50
                    }
                }
            ))
            fig_gauge.update_layout(height=280, margin=dict(t=30, b=0, l=30, r=30))
            st.plotly_chart(fig_gauge, use_container_width=True)
            
        with res_col2:
            st.markdown("#### Factor Breakdown & Clinical Guidance")
            
            # Formulating helpful recommendations based on input thresholds
            guidelines = []
            if input_sbp >= 140 or input_dbp >= 90:
                guidelines.append("🔴 **Hypertension Flag**: Blood pressure indicates Hypertension. Advise patient monitoring or pharmaceutical review.")
            elif input_sbp >= 130 or input_dbp >= 80:
                guidelines.append("🟡 **Pre-Hypertension Warning**: Blood pressure is elevated. Lifestyle updates advised.")
                
            if input_chol >= 240:
                guidelines.append("🔴 **High Cholesterol**: Patient cholesterol level is high. Low saturated-fat diet recommended.")
            elif input_chol >= 200:
                guidelines.append("🟡 **Borderline Cholesterol**: Normal-high range. Encourage healthy eating.")
                
            if input_fbs >= 126:
                guidelines.append("🔴 **Hyperglycemia Flag**: Fasting glucose indicates potential diabetes. Fasting confirmation and HbA1c test suggested.")
                
            if input_bmi >= 30:
                guidelines.append("🔴 **High BMI Status**: Patient BMI indicates obesity. Recommend nutrition and clinical workout plans.")
                
            if input_smoking == "Active":
                guidelines.append("🔴 **Tobacco Cessation**: Active smoker status. Tobacco cessation programs are high-yield options.")
                
            if input_activity < 150:
                guidelines.append("🟡 **Sedentary Lifestyle**: Physical activity is below the recommended 150 minutes/week WHO standard.")
                
            if not guidelines:
                st.info("Excellent health indicators across all tested laboratory profiles. Maintain healthy diet and lifestyle habits.")
            else:
                for guideline in guidelines:
                    st.write(guideline)
                    
            st.markdown("""
            ---
            *Disclaimer: CardioShield AI predictive diagnostics scores represent artificial intelligence classification probabilities. Check clinical validation datasets and consult certified healthcare professionals before diagnostic delivery.*
            """)


# ================= TAB 3: PREDICTIVE AI METRICS =================
with tab_model:
    st.markdown("### Clinical Risk Model Architecture & Metrics")
    st.write("Examine the performance validation data of our trained Random Forest Classifier.")
    
    col_m1, col_m2 = st.columns(2)
    
    with col_m1:
        st.markdown("#### Model Feature Importance Weights")
        feat_imp = metrics["feature_importance"]
        feat_df = pd.DataFrame(list(feat_imp.items()), columns=["Feature", "Relative Importance"]).sort_values(by="Relative Importance", ascending=True)
        
        # Map nice names for display
        name_map = {
            "Age": "Patient Age",
            "Systolic_BP": "Systolic BP",
            "Diastolic_BP": "Diastolic BP",
            "Cholesterol": "Serum Cholesterol",
            "BMI": "Body Mass Index (BMI)",
            "Fasting_Blood_Sugar": "Fasting Blood Sugar",
            "Physical_Activity_Min_Per_Week": "Weekly Physical Activity",
            "Gender_Male": "Gender (Male)",
            "Smoking_Status_Former": "Smoking Status (Former)",
            "Smoking_Status_Active": "Smoking Status (Active)"
        }
        feat_df["Feature"] = feat_df["Feature"].map(name_map).fillna(feat_df["Feature"])
        
        fig_feat = px.bar(
            feat_df,
            x="Relative Importance",
            y="Feature",
            orientation="h",
            color="Relative Importance",
            color_continuous_scale="Blues",
            title="Clinical Indicator Weights in Model Decisions"
        )
        fig_feat.update_layout(template="plotly_white", coloraxis_showscale=False)
        st.plotly_chart(fig_feat, use_container_width=True)
        
    with col_m2:
        st.markdown("#### Validation Performance Metrics")
        
        # Display Accuracy, ROC-AUC score
        roc_val = metrics["roc_auc"]
        report = metrics["classification_report"]
        
        c_sub1, c_sub2 = st.columns(2)
        with c_sub1:
            st.metric("Test Accuracy", f"{report['accuracy']*100:.1f}%")
        with c_sub2:
            st.metric("ROC-AUC Score", f"{roc_val:.3f}")
            
        st.write("**Classification Report Details:**")
        # Format Classification Report
        report_df = pd.DataFrame(report).transpose().drop(["accuracy", "macro avg", "weighted avg"], errors="ignore")
        report_df.columns = ["Precision", "Recall", "F1-Score", "Support"]
        st.dataframe(report_df.style.format("{:.3f}", subset=["Precision", "Recall", "F1-Score"]).format("{:.0f}", subset=["Support"]))
        
    st.markdown("---")
    
    col_c1, col_c2 = st.columns(2)
    with col_c1:
        st.markdown("#### Receiver Operating Characteristic (ROC) Curve")
        fpr = metrics["roc_curve"]["fpr"]
        tpr = metrics["roc_curve"]["tpr"]
        
        fig_roc = go.Figure()
        fig_roc.add_trace(go.Scatter(x=fpr, y=tpr, mode='lines', name=f'RF Classifier (AUC = {roc_val:.3f})', line=dict(color='#1e3a8a', width=3)))
        fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode='lines', name='Baseline/Random Classifier', line=dict(dash='dash', color='gray')))
        fig_roc.update_layout(
            title="ROC Curve",
            xaxis_title="False Positive Rate",
            yaxis_title="True Positive Rate",
            template="plotly_white",
            height=320,
            margin=dict(t=40, b=40, l=40, r=40)
        )
        st.plotly_chart(fig_roc, use_container_width=True)
        
    with col_c2:
        st.markdown("#### Model Confusion Matrix")
        cm = metrics["confusion_matrix"]
        
        # Display confusion matrix as table
        cm_df = pd.DataFrame(
            cm,
            columns=["Predicted: Low Risk", "Predicted: High Risk"],
            index=["Actual: Low Risk", "Actual: High Risk"]
        )
        st.write("Confusion matrix details (evaluation on test split):")
        st.dataframe(cm_df.style.background_gradient(cmap="Blues", axis=None))
