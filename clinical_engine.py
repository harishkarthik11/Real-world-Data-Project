import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
import joblib
import os

class ClinicalPredictiveModel:
    def __init__(self, data_path="data/patient_records.csv"):
        self.data_path = data_path
        self.pipeline = None
        self.features = [
            "Age", "Gender", "BMI", "Systolic_BP", "Diastolic_BP", 
            "Cholesterol", "Fasting_Blood_Sugar", "Smoking_Status", 
            "Physical_Activity_Min_Per_Week"
        ]
        self.target = "Heart_Disease_Risk"
        
    def load_data(self):
        if not os.path.exists(self.data_path):
            raise FileNotFoundError(f"Data file not found at {self.data_path}. Run patient_data_generator.py first.")
        return pd.read_csv(self.data_path)
        
    def build_and_train_pipeline(self):
        df = self.load_data()
        X = df[self.features]
        y = df[self.target]
        
        # Split train/test
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
        
        # Preprocessing setup
        numeric_features = [
            "Age", "BMI", "Systolic_BP", "Diastolic_BP", 
            "Cholesterol", "Fasting_Blood_Sugar", "Physical_Activity_Min_Per_Week"
        ]
        categorical_features = ["Gender", "Smoking_Status"]
        
        preprocessor = ColumnTransformer(
            transformers=[
                ("num", StandardScaler(), numeric_features),
                ("cat", OneHotEncoder(drop="first"), categorical_features)
            ]
        )
        
        # Classifier
        classifier = RandomForestClassifier(
            n_estimators=100, 
            max_depth=8, 
            min_samples_split=5, 
            random_state=42, 
            n_jobs=-1
        )
        
        # Full Pipeline
        self.pipeline = Pipeline(steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier)
        ])
        
        # Train model
        self.pipeline.fit(X_train, y_train)
        
        # Evaluate model
        y_pred = self.pipeline.predict(X_test)
        y_prob = self.pipeline.predict_proba(X_test)[:, 1]
        
        # Metrics
        report = classification_report(y_test, y_pred, output_dict=True)
        roc_auc = roc_auc_score(y_test, y_prob)
        conf_matrix = confusion_matrix(y_test, y_pred)
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        
        metrics = {
            "classification_report": report,
            "roc_auc": roc_auc,
            "confusion_matrix": conf_matrix.tolist(),
            "roc_curve": {"fpr": fpr.tolist(), "tpr": tpr.tolist()}
        }
        
        # Feature Importance
        # Get feature names after preprocessing
        cat_encoder = preprocessor.named_transformers_["cat"]
        encoded_cat_features = list(cat_encoder.get_feature_names_out(categorical_features))
        all_features = numeric_features + encoded_cat_features
        
        importances = classifier.feature_importances_
        feature_importance_dict = dict(zip(all_features, importances))
        # Sort by importance
        sorted_importance = dict(sorted(feature_importance_dict.items(), key=lambda item: item[1], reverse=True))
        
        metrics["feature_importance"] = sorted_importance
        
        # Save model and artifacts
        os.makedirs("models", exist_ok=True)
        joblib.dump(self.pipeline, "models/clinical_model.joblib")
        joblib.dump(metrics, "models/model_metrics.joblib")
        
        print("Model and metrics successfully trained and saved!")
        return metrics

    def predict_risk(self, input_df):
        """
        Predicts heart disease risk for a given input patient dataframe.
        """
        if self.pipeline is None:
            if os.path.exists("models/clinical_model.joblib"):
                self.pipeline = joblib.load("models/clinical_model.joblib")
            else:
                raise ValueError("Model pipeline has not been trained. Run build_and_train_pipeline() first.")
                
        # Ensure all columns exist in the same order
        for col in self.features:
            if col not in input_df.columns:
                raise ValueError(f"Missing required feature: {col}")
                
        input_data = input_df[self.features]
        probability = self.pipeline.predict_proba(input_data)[0, 1]
        prediction = self.pipeline.predict(input_data)[0]
        
        return {
            "risk_probability": probability,
            "risk_classification": "High Risk" if probability >= 0.5 else "Low Risk"
        }

if __name__ == "__main__":
    # If executed directly, train the model
    # Wait to ensure dataset exists
    if not os.path.exists("data/patient_records.csv"):
        from patient_data_generator import generate_patient_dataset
        generate_patient_dataset()
        
    engine = ClinicalPredictiveModel()
    engine.build_and_train_pipeline()
