from flask import Flask, render_template, request
import joblib
import pandas as pd
import numpy as np

app = Flask(__name__)

# Load the model
model_path = 'model.pkl'
try:
    model = joblib.load(model_path)
except Exception as e:
    print(f"Error loading model: {e}")
    model = None

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if not model:
        return "Model not loaded", 500

    try:
        # Extract features from form
        features = [
            float(request.form['age']),
            int(request.form['sex']),
            int(request.form['chest_pain_type']),
            float(request.form['resting_bp_s']),
            float(request.form['cholesterol']),
            int(request.form['fasting_blood_sugar']),
            int(request.form['resting_ecg']),
            float(request.form['max_heart_rate']),
            int(request.form['exercise_angina']),
            float(request.form['oldpeak']),
            int(request.form['ST_slope'])
        ]
        
        feature_names = ['age', 'sex', 'chest_pain_type', 'resting_bp_s', 'cholesterol', 
                         'fasting_blood_sugar', 'resting_ecg', 'max_heart_rate', 
                         'exercise_angina', 'oldpeak', 'ST_slope']
        
        # Create DataFrame for prediction
        df = pd.DataFrame([features], columns=feature_names)
        
        # Predict probability
        if hasattr(model, 'predict_proba'):
            proba = model.predict_proba(df)[0][1]
        else:
            # Fallback if predict_proba is not available (though it should be for classification)
            # This might happen if it's a regression model or SVM without probability
            # But user mentioned threshold, so likely it has probability
            proba = model.predict(df)[0] 
        
        threshold = 0.38
        prediction = 1 if proba > threshold else 0
        
        result_text = "High Risk" if prediction == 1 else "Normal"
        result_class = "critical" if prediction == 1 else "healthy"
        
        # Refine result text/class based on probability if needed, or just binary
        # User specified: 
        # Normal: Healthy Green
        # Warning: Amber
        # High Risk: Critical Red
        
        # Let's add a warning zone? E.g., 0.38 to 0.5? Or just stick to binary as per threshold request.
        # User said "consider the model.pkl with threshold 0.38".
        # But also listed "Warning Amber". 
        # Maybe I can define ranges:
        # < 0.38: Normal
        # 0.38 - 0.6: Warning? (This is arbitrary, I'll stick to binary for now unless I see a reason)
        # Actually, let's use the user's categories if possible. 
        # If prob > 0.38 it's "positive". Maybe "Warning" is for something else?
        # I'll stick to:
        # <= 0.38: Normal (Healthy Green)
        # > 0.38: High Risk (Critical Red)
        # I'll leave Amber unused for now unless I implement a middle ground, but user said "threshold 0.38", implying binary split.
        
        return render_template('result.html', 
                               prediction=result_text, 
                               probability=round(proba, 4),
                               result_class=result_class,
                               inputs=request.form)
                               
    except Exception as e:
        return f"Error during prediction: {e}", 500

if __name__ == '__main__':
    app.run(debug=True)
