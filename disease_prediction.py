# Disease Prediction and Recommendation System
# Complete implementation with FastAPI, ML models, and SHAP explainability

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder
import pickle
import shap
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field
import uvicorn
import psycopg2
from psycopg2.extras import RealDictCursor
import os
from datetime import datetime
import warnings
from triage_agent import TriageAgent
warnings.filterwarnings('ignore')

# ================================
# 1. DATABASE SETUP
# ================================

class DatabaseManager:
    def __init__(self, db_config):
        self.db_config = db_config
        self.init_database()
    
    def get_connection(self):
        return psycopg2.connect(**self.db_config)
    
    def init_database(self):
        """Initialize database tables"""
        conn = self.get_connection()
        cursor = conn.cursor()
        
        # Create symptoms table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS symptoms (
                id SERIAL PRIMARY KEY,
                symptom_name VARCHAR(100) UNIQUE NOT NULL
            )
        """)
        
        # Create diseases table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS diseases (
                id SERIAL PRIMARY KEY,
                disease_name VARCHAR(100) UNIQUE NOT NULL,
                description TEXT,
                severity VARCHAR(20)
            )
        """)
        
        # Create treatments table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS treatments (
                id SERIAL PRIMARY KEY,
                disease_id INTEGER REFERENCES diseases(id),
                treatment_type VARCHAR(50),
                treatment_description TEXT,
                dosage VARCHAR(100),
                duration VARCHAR(50)
            )
        """)
        
        # Create patient records table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS patient_records (
                id SERIAL PRIMARY KEY,
                patient_id VARCHAR(50),
                symptoms TEXT[],
                predicted_disease VARCHAR(100),
                confidence_score FLOAT,
                actual_disease VARCHAR(100),
                prediction_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        
        # Create disease-symptom mapping
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS disease_symptoms (
                id SERIAL PRIMARY KEY,
                disease_id INTEGER REFERENCES diseases(id),
                symptom_id INTEGER REFERENCES symptoms(id),
                frequency FLOAT DEFAULT 0.5
            )
        """)
        
        conn.commit()
        cursor.close()
        conn.close()
    
    def insert_sample_data(self):
        """Insert sample medical data"""
        conn = self.get_connection()
        cursor = conn.cursor()
        
        # Sample symptoms
        symptoms = [
            'fever', 'headache', 'cough', 'sore_throat', 'runny_nose',
            'body_aches', 'fatigue', 'nausea', 'vomiting', 'diarrhea',
            'chest_pain', 'shortness_of_breath', 'dizziness', 'skin_rash',
            'joint_pain', 'muscle_pain', 'chills', 'sweating',
            'loss_of_appetite', 'weight_loss', 'abdominal_pain',
            'back_pain', 'neck_stiffness', 'confusion', 'seizures'
        ]
        
        for symptom in symptoms:
            cursor.execute("""
                INSERT INTO symptoms (symptom_name) VALUES (%s)
                ON CONFLICT (symptom_name) DO NOTHING
            """, (symptom,))
        
        # Sample diseases
        diseases = [
            ('Common Cold', 'Viral infection of upper respiratory tract', 'Mild'),
            ('Influenza', 'Viral infection affecting respiratory system', 'Moderate'),
            ('Pneumonia', 'Infection that inflames air sacs in lungs', 'Severe'),
            ('Migraine', 'Severe recurring headache', 'Moderate'),
            ('Food Poisoning', 'Illness from contaminated food', 'Moderate'),
            ('Hypertension', 'High blood pressure', 'Moderate'),
            ('Diabetes', 'High blood sugar levels', 'Moderate'),
            ('Asthma', 'Airways narrow and swell', 'Moderate'),
            ('Gastritis', 'Inflammation of stomach lining', 'Mild'),
            ('Arthritis', 'Joint inflammation', 'Moderate')
        ]
        
        for disease_name, description, severity in diseases:
            cursor.execute("""
                INSERT INTO diseases (disease_name, description, severity) VALUES (%s, %s, %s)
                ON CONFLICT (disease_name) DO NOTHING
            """, (disease_name, description, severity))
        
        # Sample treatments
        treatments = [
            (1, 'Medication', 'Rest and fluids, Paracetamol for fever', '500mg', '3-5 days'),
            (2, 'Medication', 'Antiviral drugs, Rest, Fluids', 'As prescribed', '5-7 days'),
            (3, 'Medication', 'Antibiotics, Oxygen therapy', 'As prescribed', '7-14 days'),
            (4, 'Medication', 'Pain relievers, Rest in dark room', '400mg ibuprofen', 'As needed'),
            (5, 'Lifestyle', 'Rehydration, BRAT diet', 'Oral rehydration salts', '2-3 days'),
            (6, 'Medication', 'ACE inhibitors, Lifestyle changes', 'As prescribed', 'Ongoing'),
            (7, 'Medication', 'Insulin, Diet control, Exercise', 'As prescribed', 'Ongoing'),
            (8, 'Medication', 'Bronchodilators, Avoid triggers', 'As prescribed', 'Ongoing'),
            (9, 'Medication', 'Antacids, Avoid spicy food', 'As needed', '1-2 weeks'),
            (10, 'Medication', 'Anti-inflammatory drugs, Physiotherapy', 'As prescribed', 'Ongoing')
        ]
        
        for disease_id, treatment_type, description, dosage, duration in treatments:
            cursor.execute("""
                INSERT INTO treatments (disease_id, treatment_type, treatment_description, dosage, duration)
                VALUES (%s, %s, %s, %s, %s)
            """, (disease_id, treatment_type, description, dosage, duration))
        
        conn.commit()
        cursor.close()
        conn.close()

# ================================
# 2. MACHINE LEARNING MODELS
# ================================

class DiseasePredictor:
    def __init__(self):
        self.models = {
            'naive_bayes': MultinomialNB(alpha=1.0),
            'decision_tree': DecisionTreeClassifier(random_state=42, max_depth=10),
            'random_forest': RandomForestClassifier(n_estimators=100, random_state=42)
        }
        self.label_encoder = LabelEncoder()
        self.symptom_columns = []
        self.best_model = None
        self.best_model_name = None
        self.explainer = None
        
    def generate_synthetic_data(self, n_samples=2000):
        """Generate synthetic medical data for training"""
        np.random.seed(42)
        
        # Define disease-symptom relationships
        disease_symptoms = {
            'Common Cold': ['fever', 'cough', 'sore_throat', 'runny_nose', 'headache'],
            'Influenza': ['fever', 'body_aches', 'fatigue', 'headache', 'cough', 'chills'],
            'Pneumonia': ['fever', 'cough', 'chest_pain', 'shortness_of_breath', 'fatigue'],
            'Migraine': ['headache', 'nausea', 'dizziness', 'sensitivity_to_light'],
            'Food Poisoning': ['nausea', 'vomiting', 'diarrhea', 'abdominal_pain', 'fever'],
            'Hypertension': ['headache', 'dizziness', 'chest_pain', 'shortness_of_breath'],
            'Diabetes': ['fatigue', 'weight_loss', 'frequent_urination', 'excessive_thirst'],
            'Asthma': ['shortness_of_breath', 'cough', 'chest_pain', 'wheezing'],
            'Gastritis': ['abdominal_pain', 'nausea', 'loss_of_appetite', 'bloating'],
            'Arthritis': ['joint_pain', 'muscle_pain', 'stiffness', 'swelling']
        }
        
        # All possible symptoms
        all_symptoms = [
            'fever', 'headache', 'cough', 'sore_throat', 'runny_nose',
            'body_aches', 'fatigue', 'nausea', 'vomiting', 'diarrhea',
            'chest_pain', 'shortness_of_breath', 'dizziness', 'skin_rash',
            'joint_pain', 'muscle_pain', 'chills', 'sweating',
            'loss_of_appetite', 'weight_loss', 'abdominal_pain',
            'sensitivity_to_light', 'frequent_urination', 'excessive_thirst',
            'wheezing', 'bloating', 'stiffness', 'swelling'
        ]
        
        self.symptom_columns = all_symptoms
        
        # Generate data
        data = []
        diseases = list(disease_symptoms.keys())
        
        for _ in range(n_samples):
            # Random disease
            disease = np.random.choice(diseases)
            
            # Create symptom vector
            symptom_vector = {symptom: 0 for symptom in all_symptoms}
            
            # Add primary symptoms for the disease
            primary_symptoms = disease_symptoms[disease]
            for symptom in primary_symptoms:
                if symptom in all_symptoms:
                    # Primary symptoms have higher probability
                    symptom_vector[symptom] = np.random.choice([0, 1], p=[0.2, 0.8])
            
            # Add some random symptoms (noise)
            for symptom in all_symptoms:
                if symptom not in primary_symptoms:
                    # Random symptoms have lower probability
                    symptom_vector[symptom] = np.random.choice([0, 1], p=[0.9, 0.1])
            
            # Create record
            record = list(symptom_vector.values()) + [disease]
            data.append(record)
        
        # Create DataFrame
        columns = all_symptoms + ['disease']
        df = pd.DataFrame(data, columns=columns)
        return df
    
    def train_models(self):
        """Train multiple ML models and select the best one"""
        print("Generating synthetic training data...")
        df = self.generate_synthetic_data()
        
        # Prepare features and target
        X = df[self.symptom_columns]
        y = df['disease']
        
        # Encode target labels
        y_encoded = self.label_encoder.fit_transform(y)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
        )
        
        best_score = 0
        results = {}
        
        print("\nTraining models...")
        for model_name, model in self.models.items():
            # Train model
            model.fit(X_train, y_train)
            
            # Cross-validation
            cv_scores = cross_val_score(model, X_train, y_train, cv=5)
            
            # Test accuracy
            test_pred = model.predict(X_test)
            test_accuracy = accuracy_score(y_test, test_pred)
            
            results[model_name] = {
                'cv_mean': cv_scores.mean(),
                'cv_std': cv_scores.std(),
                'test_accuracy': test_accuracy
            }
            
            print(f"{model_name}:")
            print(f"  CV Score: {cv_scores.mean():.4f} (+/- {cv_scores.std()*2:.4f})")
            print(f"  Test Accuracy: {test_accuracy:.4f}")
            
            # Select best model
            if test_accuracy > best_score:
                best_score = test_accuracy
                self.best_model = model
                self.best_model_name = model_name
        
        print(f"\nBest model: {self.best_model_name} with accuracy: {best_score:.4f}")
        
        # Initialize SHAP explainer for the best model
        if self.best_model_name == 'decision_tree':
            self.explainer = shap.TreeExplainer(self.best_model)
        else:
            # Use a sample of training data for other models
            self.explainer = shap.KernelExplainer(
                self.best_model.predict_proba, 
                X_train.sample(100)
            )
        
        return results
    
    def predict_disease(self, symptoms):
        """Predict disease from symptoms"""
        if self.best_model is None:
            raise ValueError("Model not trained yet!")
        
        # Create feature vector
        feature_vector = [1 if symptom in symptoms else 0 for symptom in self.symptom_columns]
        feature_vector = np.array(feature_vector).reshape(1, -1)
        
        # Predict
        prediction = self.best_model.predict(feature_vector)[0]
        probabilities = self.best_model.predict_proba(feature_vector)[0]
        
        # Get disease name
        disease_name = self.label_encoder.inverse_transform([prediction])[0]
        confidence = probabilities[prediction]
        
        return disease_name, confidence
    
    def get_explanation(self, symptoms):
        """Get SHAP explanation for prediction"""
        if self.explainer is None:
            return None
        
        # Create feature vector
        feature_vector = [1 if symptom in symptoms else 0 for symptom in self.symptom_columns]
        feature_vector = pd.DataFrame([feature_vector], columns=self.symptom_columns)
        
        try:
            # Get SHAP values
            shap_values = self.explainer.shap_values(feature_vector)
            
            # For multiclass, get values for predicted class
            if len(shap_values.shape) == 3:
                prediction = self.best_model.predict(feature_vector)[0]
                shap_values = shap_values[0][prediction]
            else:
                shap_values = shap_values[0]
            
            # Create explanation
            explanation = []
            for i, (symptom, importance) in enumerate(zip(self.symptom_columns, shap_values)):
                if feature_vector.iloc[0, i] == 1 and abs(importance) > 0.01:
                    explanation.append({
                        'symptom': symptom,
                        'importance': float(importance),
                        'contribution': 'positive' if importance > 0 else 'negative'
                    })
            
            # Sort by importance
            explanation.sort(key=lambda x: abs(x['importance']), reverse=True)
            return explanation
        
        except Exception as e:
            print(f"Error generating explanation: {e}")
            return None
    
    def save_model(self, filepath):
        """Save trained model"""
        model_data = {
            'best_model': self.best_model,
            'best_model_name': self.best_model_name,
            'label_encoder': self.label_encoder,
            'symptom_columns': self.symptom_columns
        }
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
    
    def load_model(self, filepath):
        """Load trained model"""
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)
        
        self.best_model = model_data['best_model']
        self.best_model_name = model_data['best_model_name']
        self.label_encoder = model_data['label_encoder']
        self.symptom_columns = model_data['symptom_columns']
        self._rebuild_explainer()

    def _rebuild_explainer(self):
        """SHAP explainers are not pickled, so rebuild one after loading a saved model."""
        try:
            background = self.generate_synthetic_data(300)[self.symptom_columns]
            if self.best_model_name == 'decision_tree':
                self.explainer = shap.TreeExplainer(self.best_model)
            else:
                self.explainer = shap.KernelExplainer(self.best_model.predict_proba, background.sample(50, random_state=0))
        except Exception as e:
            print(f"Could not rebuild SHAP explainer: {e}")
            self.explainer = None

    def predict_top_k(self, symptoms, k=3):
        """Return the k most likely diseases with probabilities, best first."""
        if self.best_model is None:
            raise ValueError("Model not trained yet!")
        vector = pd.DataFrame([[1 if s in symptoms else 0 for s in self.symptom_columns]],
                              columns=self.symptom_columns)
        probabilities = self.best_model.predict_proba(vector)[0]
        order = np.argsort(probabilities)[::-1][:k]
        labels = self.label_encoder.inverse_transform(self.best_model.classes_[order])
        return [{'disease': str(label), 'probability': float(probabilities[i])}
                for label, i in zip(labels, order)]

# ================================
# 3. FLASK WEB APPLICATION
# ================================


# Database configuration comes from the environment (see .env.example).
# PostgreSQL is optional: without it the app runs in in-memory mode.
DB_CONFIG = {
    'host': os.environ.get('DB_HOST', 'localhost'),
    'database': os.environ.get('DB_NAME', 'disease_prediction'),
    'user': os.environ.get('DB_USER', 'postgres'),
    'password': os.environ.get('DB_PASSWORD', ''),
    'port': int(os.environ.get('DB_PORT', '5432'))
}

# Initialize components
db_manager = None
if os.environ.get('DB_ENABLED', '1') == '1':
    try:
        db_manager = DatabaseManager(DB_CONFIG)
        db_manager.insert_sample_data()
        print("Database initialized successfully!")
    except Exception as e:
        print(f"Database connection failed: {e}")
        print("Using in-memory mode...")
        db_manager = None

predictor = DiseasePredictor()
triage_agent = TriageAgent(predictor)
MODEL_PATH = 'disease_model.pkl'


def ensure_model():
    """Load the saved model, or train and save one on first start."""
    if predictor.best_model is not None:
        return
    if os.path.exists(MODEL_PATH):
        predictor.load_model(MODEL_PATH)
    else:
        predictor.train_models()
        predictor.save_model(MODEL_PATH)


@asynccontextmanager
async def lifespan(_app):
    ensure_model()
    yield


app = FastAPI(title="Disease Prediction & Triage API", version="2.0.0", lifespan=lifespan)

# HTML Template
HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Disease Prediction System</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body { 
            font-family: 'Segoe UI', sans-serif; 
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            color: #333;
        }
        .container { 
            max-width: 1200px; 
            margin: 0 auto; 
            padding: 20px; 
        }
        .header {
            text-align: center;
            margin-bottom: 30px;
            color: white;
        }
        .header h1 { font-size: 2.5em; margin-bottom: 10px; }
        .header p { font-size: 1.2em; opacity: 0.9; }
        
        .card {
            background: white;
            border-radius: 15px;
            padding: 30px;
            box-shadow: 0 10px 30px rgba(0,0,0,0.2);
            margin-bottom: 30px;
        }
        
        .symptom-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 15px;
            margin: 20px 0;
        }
        
        .symptom-checkbox {
            display: flex;
            align-items: center;
            padding: 10px;
            border: 2px solid #e0e0e0;
            border-radius: 8px;
            transition: all 0.3s ease;
            cursor: pointer;
        }
        
        .symptom-checkbox:hover {
            border-color: #667eea;
            background-color: #f8f9ff;
        }
        
        .symptom-checkbox input[type="checkbox"] {
            margin-right: 10px;
            transform: scale(1.2);
        }
        
        .symptom-checkbox input[type="checkbox"]:checked + label {
            color: #667eea;
            font-weight: bold;
        }
        
        .btn {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            border: none;
            padding: 15px 30px;
            border-radius: 8px;
            font-size: 1.1em;
            cursor: pointer;
            transition: transform 0.3s ease;
            width: 100%;
            margin-top: 20px;
        }
        
        .btn:hover { transform: translateY(-2px); }
        
        .results {
            display: none;
            margin-top: 30px;
        }
        
        .prediction-result {
            background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
            color: white;
            padding: 20px;
            border-radius: 10px;
            margin-bottom: 20px;
        }
        
        .prediction-result h3 { margin-bottom: 10px; }
        .confidence-bar {
            background: rgba(255,255,255,0.3);
            height: 10px;
            border-radius: 5px;
            margin-top: 10px;
        }
        
        .confidence-fill {
            background: white;
            height: 100%;
            border-radius: 5px;
            transition: width 1s ease;
        }
        
        .explanation {
            background: #f8f9ff;
            border-left: 4px solid #667eea;
            padding: 20px;
            border-radius: 0 10px 10px 0;
        }
        
        .explanation-item {
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 8px 0;
            border-bottom: 1px solid #e0e0e0;
        }
        
        .explanation-item:last-child { border-bottom: none; }
        
        .importance-positive { color: #28a745; }
        .importance-negative { color: #dc3545; }
        
        .treatment-card {
            background: #fff3cd;
            border: 1px solid #ffeaa7;
            border-radius: 10px;
            padding: 20px;
            margin-top: 20px;
        }
        
        .treatment-card h4 { color: #856404; margin-bottom: 10px; }
        
        .loading {
            display: none;
            text-align: center;
            padding: 20px;
        }
        
        .spinner {
            border: 4px solid #f3f3f3;
            border-top: 4px solid #667eea;
            border-radius: 50%;
            width: 40px;
            height: 40px;
            animation: spin 1s linear infinite;
            margin: 0 auto 20px;
        }
        
        @keyframes spin {
            0% { transform: rotate(0deg); }
            100% { transform: rotate(360deg); }
        }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>🏥 Disease Prediction System</h1>
            <p>AI-powered medical diagnosis assistance with explainable predictions</p>
        </div>
        
        <div class="card">
            <h2>Select Your Symptoms</h2>
            <p>Choose all symptoms you are currently experiencing:</p>
            
            <div class="symptom-grid" id="symptomGrid">
                <!-- Symptoms will be loaded here -->
            </div>
            
            <button class="btn" onclick="predictDisease()">🔍 Predict Disease</button>
            
            <div class="loading" id="loading">
                <div class="spinner"></div>
                <p>Analyzing symptoms and generating prediction...</p>
            </div>
            
            <div class="results" id="results">
                <div class="prediction-result" id="predictionResult">
                    <!-- Prediction results will appear here -->
                </div>
                
                <div class="explanation" id="explanation">
                    <!-- SHAP explanation will appear here -->
                </div>
                
                <div class="treatment-card" id="treatmentCard">
                    <!-- Treatment recommendations will appear here -->
                </div>
            </div>
        </div>
    </div>
    
    <script>
        const symptoms = [
            'fever', 'headache', 'cough', 'sore_throat', 'runny_nose',
            'body_aches', 'fatigue', 'nausea', 'vomiting', 'diarrhea',
            'chest_pain', 'shortness_of_breath', 'dizziness', 'skin_rash',
            'joint_pain', 'muscle_pain', 'chills', 'sweating',
            'loss_of_appetite', 'weight_loss', 'abdominal_pain'
        ];
        
        // Load symptoms into grid
        function loadSymptoms() {
            const grid = document.getElementById('symptomGrid');
            grid.innerHTML = '';
            
            symptoms.forEach(symptom => {
                const div = document.createElement('div');
                div.className = 'symptom-checkbox';
                div.innerHTML = `
                    <input type="checkbox" id="${symptom}" value="${symptom}">
                    <label for="${symptom}">${symptom.replace('_', ' ').toUpperCase()}</label>
                `;
                grid.appendChild(div);
            });
        }
        
        // Get selected symptoms
        function getSelectedSymptoms() {
            const checkboxes = document.querySelectorAll('#symptomGrid input[type="checkbox"]:checked');
            return Array.from(checkboxes).map(cb => cb.value);
        }
        
        // Predict disease
        async function predictDisease() {
            const selectedSymptoms = getSelectedSymptoms();
            
            if (selectedSymptoms.length === 0) {
                alert('Please select at least one symptom.');
                return;
            }
            
            // Show loading
            document.getElementById('loading').style.display = 'block';
            document.getElementById('results').style.display = 'none';
            
            try {
                const response = await fetch('/predict', {
                    method: 'POST',
                    headers: {
                        'Content-Type': 'application/json',
                    },
                    body: JSON.stringify({ symptoms: selectedSymptoms })
                });
                
                const data = await response.json();
                
                if (data.success) {
                    displayResults(data);
                } else {
                    alert('Error: ' + data.error);
                }
            } catch (error) {
                alert('Network error: ' + error.message);
            } finally {
                document.getElementById('loading').style.display = 'none';
            }
        }
        
        // Display results
        function displayResults(data) {
            const resultsDiv = document.getElementById('results');
            const predictionDiv = document.getElementById('predictionResult');
            const explanationDiv = document.getElementById('explanation');
            const treatmentDiv = document.getElementById('treatmentCard');
            
            // Prediction result
            const confidence = Math.round(data.confidence * 100);
            predictionDiv.innerHTML = `
                <h3>🎯 Predicted Disease: ${data.disease}</h3>
                <p><strong>Confidence:</strong> ${confidence}%</p>
                <div class="confidence-bar">
                    <div class="confidence-fill" style="width: ${confidence}%"></div>
                </div>
                <p style="margin-top: 10px; font-size: 0.9em; opacity: 0.9;">
                    ⚠️ This is an AI prediction for informational purposes only. Please consult a healthcare professional for proper diagnosis.
                </p>
            `;
            
            // Explanation
            if (data.explanation && data.explanation.length > 0) {
                let explanationHTML = '<h4>🧠 AI Explanation (SHAP Analysis)</h4><p>Symptom contributions to the prediction:</p>';
                
                data.explanation.forEach(item => {
                    const importanceClass = item.contribution === 'positive' ? 'importance-positive' : 'importance-negative';
                    const icon = item.contribution === 'positive' ? '↗️' : '↘️';
                    explanationHTML += `
                        <div class="explanation-item">
                            <span>${item.symptom.replace('_', ' ').toUpperCase()}</span>
                            <span class="${importanceClass}">${icon} ${Math.abs(item.importance).toFixed(3)}</span>
                        </div>
                    `;
                });
                
                explanationDiv.innerHTML = explanationHTML;
            } else {
                explanationDiv.innerHTML = '<h4>🧠 AI Explanation</h4><p>Explanation not available for this prediction.</p>';
            }
            
            // Treatment recommendations
            if (data.treatments && data.treatments.length > 0) {
                let treatmentHTML = '<h4>💊 Recommended Treatments</h4>';
                
                data.treatments.forEach(treatment => {
                    treatmentHTML += `
                        <div style="margin-bottom: 15px; padding: 10px; background: white; border-radius: 5px;">
                            <strong>${treatment.treatment_type}:</strong> ${treatment.treatment_description}<br>
                            <small><strong>Dosage:</strong> ${treatment.dosage} | <strong>Duration:</strong> ${treatment.duration}</small>
                        </div>
                    `;
                });
                
                treatmentDiv.innerHTML = treatmentHTML;
            } else {
                treatmentDiv.innerHTML = '<h4>💊 Treatment Information</h4><p>Please consult a healthcare professional for treatment recommendations.</p>';
            }
            
            resultsDiv.style.display = 'block';
        }
        
        // Initialize
        loadSymptoms();
    </script>
</body>
</html>
"""

class PredictRequest(BaseModel):
    symptoms: list[str] = Field(default_factory=list)


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    messages: list[ChatMessage] = Field(default_factory=list)


def _error(message, status):
    return JSONResponse({'success': False, 'error': message}, status_code=status)


def _fetch_treatments(disease):
    """Treatments from PostgreSQL when it is available, otherwise an empty list."""
    if not db_manager:
        return []
    try:
        conn = db_manager.get_connection()
        cursor = conn.cursor(cursor_factory=RealDictCursor)
        cursor.execute("""
            SELECT t.treatment_type, t.treatment_description, t.dosage, t.duration
            FROM treatments t
            JOIN diseases d ON t.disease_id = d.id
            WHERE d.disease_name = %s
        """, (disease,))
        treatments = cursor.fetchall()
        cursor.close()
        conn.close()
        return treatments
    except Exception as e:
        print(f"Error fetching treatments: {e}")
        return []


def _store_prediction(symptoms, disease, confidence):
    if not db_manager:
        return
    try:
        conn = db_manager.get_connection()
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO patient_records (patient_id, symptoms, predicted_disease, confidence_score)
            VALUES (%s, %s, %s, %s)
        """, ('anonymous', symptoms, disease, float(confidence)))
        conn.commit()
        cursor.close()
        conn.close()
    except Exception as e:
        print(f"Error storing prediction: {e}")


@app.get('/', response_class=HTMLResponse, include_in_schema=False)
def index():
    return HTML_TEMPLATE


# Plain `def` endpoints run in FastAPI's threadpool, so blocking sklearn/SHAP/DB calls
# do not stall the event loop.
@app.post('/predict')
def predict(body: PredictRequest):
    if not body.symptoms:
        return _error('No symptoms provided', 400)
    if predictor.best_model is None:
        return _error('Model not trained yet', 503)
    try:
        disease, confidence = predictor.predict_disease(body.symptoms)
        explanation = predictor.get_explanation(body.symptoms)
        treatments = _fetch_treatments(disease)
        _store_prediction(body.symptoms, disease, confidence)
        return {
            'success': True,
            'disease': disease,
            'confidence': float(confidence),
            'explanation': explanation,
            'treatments': treatments
        }
    except Exception as e:
        return _error(str(e), 500)


@app.post('/agent/chat')
def agent_chat(body: ChatRequest):
    """Agentic symptom triage. Body: {"messages": [{"role": "user", "content": "..."}]}"""
    if predictor.best_model is None:
        return _error('Model not trained yet', 503)
    try:
        result = triage_agent.chat([m.model_dump() for m in body.messages])
    except ValueError as e:
        return _error(str(e), 400)
    return {'success': True, **result.to_dict()}


@app.get('/agent/status')
def agent_status():
    cfg = triage_agent.llm_config
    return {'success': True, 'mode': f'llm:{cfg.model}' if cfg else 'offline'}


@app.post('/train')
def train_model():
    """Train the ML models"""
    try:
        results = predictor.train_models()
        predictor.save_model(MODEL_PATH)
        return {
            'success': True,
            'message': 'Model trained successfully',
            'results': results,
            'best_model': predictor.best_model_name
        }
    except Exception as e:
        return _error(str(e), 500)


@app.get('/stats')
def get_stats():
    """Get prediction statistics"""
    if not db_manager:
        return _error('Database not available', 503)
    try:
        conn = db_manager.get_connection()
        cursor = conn.cursor(cursor_factory=RealDictCursor)
        cursor.execute("SELECT COUNT(*) as total FROM patient_records")
        total_predictions = cursor.fetchone()['total']
        cursor.execute("""
            SELECT predicted_disease, COUNT(*) as count
            FROM patient_records
            GROUP BY predicted_disease
            ORDER BY count DESC
        """)
        disease_stats = cursor.fetchall()
        cursor.execute("SELECT AVG(confidence_score) as avg_confidence FROM patient_records")
        avg_confidence = cursor.fetchone()['avg_confidence']
        cursor.close()
        conn.close()
        return {
            'success': True,
            'total_predictions': total_predictions,
            'disease_distribution': disease_stats,
            'average_confidence': float(avg_confidence) if avg_confidence else 0
        }
    except Exception as e:
        return _error(str(e), 500)


def serve():
    """Run the API with uvicorn. HOST / PORT / DEBUG come from the environment."""
    uvicorn.run(app, host=os.environ.get('HOST', '127.0.0.1'), port=int(os.environ.get('PORT', '5000')),
                log_level='debug' if os.environ.get('DEBUG') == '1' else 'info')

# ================================
# 4. COMMAND LINE INTERFACE
# ================================

def run_cli():
    """Command line interface for the disease prediction system"""
    print("=" * 60)
    print("🏥 DISEASE PREDICTION SYSTEM - CLI MODE")
    print("=" * 60)
    
    # Check if model exists
    if os.path.exists('disease_model.pkl'):
        print("Loading existing model...")
        predictor.load_model('disease_model.pkl')
        print("✅ Model loaded successfully!")
    else:
        print("No existing model found. Training new model...")
        predictor.train_models()
        predictor.save_model('disease_model.pkl')
        print("✅ Model trained and saved!")
    
    print("\nAvailable symptoms:")
    for i, symptom in enumerate(predictor.symptom_columns, 1):
        print(f"{i:2d}. {symptom.replace('_', ' ').title()}")
    
    while True:
        print("\n" + "-" * 60)
        print("Enter symptoms (comma-separated numbers or symptom names):")
        print("Type 'quit' to exit, 'retrain' to retrain model")
        
        user_input = input("\nYour input: ").strip().lower()
        
        if user_input == 'quit':
            print("Thank you for using the Disease Prediction System!")
            break
        elif user_input == 'retrain':
            print("Retraining model...")
            predictor.train_models()
            predictor.save_model('disease_model.pkl')
            print("✅ Model retrained successfully!")
            continue
        
        try:
            # Parse input
            symptoms = []
            if user_input.replace(',', '').replace(' ', '').isdigit():
                # Input is numbers
                numbers = [int(x.strip()) for x in user_input.split(',')]
                for num in numbers:
                    if 1 <= num <= len(predictor.symptom_columns):
                        symptoms.append(predictor.symptom_columns[num-1])
            else:
                # Input is symptom names
                input_symptoms = [x.strip().replace(' ', '_') for x in user_input.split(',')]
                for symptom in input_symptoms:
                    if symptom in predictor.symptom_columns:
                        symptoms.append(symptom)
            
            if not symptoms:
                print("❌ No valid symptoms found. Please try again.")
                continue
            
            print(f"\nSelected symptoms: {[s.replace('_', ' ').title() for s in symptoms]}")
            
            # Make prediction
            disease, confidence = predictor.predict_disease(symptoms)
            
            print("\n" + "=" * 50)
            print("🎯 PREDICTION RESULTS")
            print("=" * 50)
            print(f"Predicted Disease: {disease}")
            print(f"Confidence: {confidence:.2%}")
            
            # Get explanation
            explanation = predictor.get_explanation(symptoms)
            if explanation:
                print(f"\n🧠 SHAP EXPLANATION:")
                print("-" * 30)
                for item in explanation[:5]:  # Show top 5
                    contrib = "+" if item['contribution'] == 'positive' else "-"
                    print(f"{contrib} {item['symptom'].replace('_', ' ').title()}: "
                          f"{abs(item['importance']):.3f}")
            
            # Get treatments
            if db_manager:
                try:
                    conn = db_manager.get_connection()
                    cursor = conn.cursor(cursor_factory=RealDictCursor)
                    
                    cursor.execute("""
                        SELECT t.treatment_type, t.treatment_description, t.dosage, t.duration
                        FROM treatments t
                        JOIN diseases d ON t.disease_id = d.id
                        WHERE d.disease_name = %s
                    """, (disease,))
                    
                    treatments = cursor.fetchall()
                    
                    if treatments:
                        print(f"\n💊 TREATMENT RECOMMENDATIONS:")
                        print("-" * 40)
                        for treatment in treatments:
                            print(f"Type: {treatment['treatment_type']}")
                            print(f"Description: {treatment['treatment_description']}")
                            print(f"Dosage: {treatment['dosage']}")
                            print(f"Duration: {treatment['duration']}")
                            print()
                    
                    cursor.close()
                    conn.close()
                except Exception as e:
                    print(f"Could not fetch treatments: {e}")
            
            print("⚠️  DISCLAIMER: This is an AI prediction for informational")
            print("   purposes only. Please consult a healthcare professional.")
            
        except Exception as e:
            print(f"❌ Error: {e}")

# ================================
# 5. MAIN EXECUTION
# ================================

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        if sys.argv[1] == 'train':
            # Train model only
            print("Training disease prediction model...")
            predictor.train_models()
            predictor.save_model('disease_model.pkl')
            print("Model trained and saved!")
            
        elif sys.argv[1] == 'cli':
            # Run CLI interface
            run_cli()
            
        elif sys.argv[1] == 'web':
            # Run web server
            # Load existing model if available
            if os.path.exists('disease_model.pkl'):
                print("Loading existing model...")
                predictor.load_model('disease_model.pkl')
            else:
                print("Training new model...")
                predictor.train_models()
                predictor.save_model('disease_model.pkl')
            
            print("Starting web server...")
            print("Access the application at: http://localhost:5000")
            serve()
        else:
            print("Usage:")
            print("  python disease_prediction.py train  # Train model only")
            print("  python disease_prediction.py cli    # CLI interface")
            print("  python disease_prediction.py web    # Web interface")
    else:
        # Default: run web interface
        print("🏥 Disease Prediction and Recommendation System")
        print("=" * 50)
        
        # Load or train model
        if os.path.exists('disease_model.pkl'):
            print("Loading existing model...")
            predictor.load_model('disease_model.pkl')
        else:
            print("Training new model...")
            predictor.train_models()
            predictor.save_model('disease_model.pkl')
        
        print("Starting web server...")
        print("📱 Access at: http://localhost:5000")
        print("🔬 API endpoints:")
        print("  POST /predict - Make disease prediction (interactive docs at /docs)")
        print("  POST /train   - Retrain model")
        print("  GET  /stats   - Get prediction statistics")
        print("\nOptional: set DB_* env vars for PostgreSQL, LLM_* for the agent (see .env.example)")
        
        serve()