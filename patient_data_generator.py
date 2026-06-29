import pandas as pd
import numpy as np
import os

def generate_patient_dataset(num_patients=5000, random_seed=42):
    np.random.seed(random_seed)
    
    # 1. Demographics
    patient_ids = [f"PAT-{i:05d}" for i in range(1, num_patients + 1)]
    age = np.random.normal(52, 14, num_patients).astype(int)
    age = np.clip(age, 18, 90) # Clip age between 18 and 90
    
    gender = np.random.choice(["Male", "Female"], size=num_patients, p=[0.49, 0.51])
    
    # 2. Physiological readings with dependencies on Age
    # BMI: Mean 27.5, SD 5.5, slightly correlated with age
    bmi = np.random.normal(26.5 + 0.02 * age, 5.0, num_patients)
    bmi = np.clip(bmi, 15.0, 50.0).round(1)
    
    # Systolic & Diastolic Blood Pressure: strongly correlated with age and BMI
    systolic_bp = np.random.normal(110 + 0.25 * age + 0.4 * (bmi - 25), 10, num_patients)
    systolic_bp = np.clip(systolic_bp, 90, 190).astype(int)
    
    diastolic_bp = np.random.normal(70 + 0.12 * age + 0.25 * (bmi - 25), 8, num_patients)
    diastolic_bp = np.clip(diastolic_bp, 55, 115).astype(int)
    
    # Cholesterol (mg/dL): correlated with age and BMI
    cholesterol = np.random.normal(180 + 0.5 * age + 1.2 * (bmi - 25), 25, num_patients)
    cholesterol = np.clip(cholesterol, 120, 320).astype(int)
    
    # Fasting Blood Sugar (mg/dL): correlated with BMI
    fasting_blood_sugar = np.random.normal(90 + 0.6 * (bmi - 25), 15, num_patients)
    # Add a small subset of diabetic patients with much higher glucose levels
    diabetic_indices = np.random.choice(num_patients, size=int(0.08 * num_patients), replace=False)
    fasting_blood_sugar[diabetic_indices] += np.random.uniform(40, 120, len(diabetic_indices))
    fasting_blood_sugar = np.clip(fasting_blood_sugar, 70, 260).astype(int)
    
    # 3. Lifestyle factors
    smoking_status = np.random.choice(
        ["Never", "Former", "Active"], 
        size=num_patients, 
        p=[0.55, 0.25, 0.20]
    )
    
    # Physical Activity (minutes per week): slightly negatively correlated with BMI
    physical_activity = np.random.exponential(180 - 1.5 * (bmi - 25), num_patients)
    physical_activity = np.clip(physical_activity, 0, 900).astype(int)
    
    # 4. Target Label Generation: Heart Disease Risk (using a logistic equation)
    # Normalizing features to compute logits
    age_norm = (age - 50) / 15
    bmi_norm = (bmi - 25) / 5
    sbp_norm = (systolic_bp - 120) / 15
    chol_norm = (cholesterol - 200) / 30
    fbs_norm = (fasting_blood_sugar - 100) / 20
    
    smoker_val = np.select(
        [smoking_status == "Never", smoking_status == "Former", smoking_status == "Active"],
        [0.0, 0.5, 1.5]
    )
    activity_norm = (physical_activity - 150) / 100
    
    # Compute probability using sigmoid
    # Base risk is negative (logit offset)
    logit = (
        -2.2 
        + 0.8 * age_norm 
        + 0.45 * bmi_norm 
        + 0.65 * sbp_norm 
        + 0.5 * chol_norm 
        + 0.4 * fbs_norm 
        + 0.6 * smoker_val 
        - 0.3 * activity_norm
    )
    
    # Sigmoid function
    prob = 1 / (1 + np.exp(-logit))
    
    # Sample outcomes (0 or 1) based on probabilities
    heart_disease_risk = np.random.binomial(1, prob)
    
    # Build dataframe
    df = pd.DataFrame({
        "Patient_ID": patient_ids,
        "Age": age,
        "Gender": gender,
        "BMI": bmi,
        "Systolic_BP": systolic_bp,
        "Diastolic_BP": diastolic_bp,
        "Cholesterol": cholesterol,
        "Fasting_Blood_Sugar": fasting_blood_sugar,
        "Smoking_Status": smoking_status,
        "Physical_Activity_Min_Per_Week": physical_activity,
        "Heart_Disease_Risk": heart_disease_risk
    })
    
    # Create the output data folder if it doesn't exist
    os.makedirs("data", exist_ok=True)
    df.to_csv("data/patient_records.csv", index=False)
    print(f"Dataset generated successfully! Saved 5000 records to 'data/patient_records.csv'.")
    print(f"Risk Prevalence: {heart_disease_risk.mean() * 100:.2f}%")

if __name__ == "__main__":
    generate_patient_dataset()
