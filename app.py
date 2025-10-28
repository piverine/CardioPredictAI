from flask import Flask, request, render_template
import pickle
import numpy as np
import pandas as pd

app = Flask(__name__)

# Load the model, scaler, and column list
model = pickle.load(open('heart_model.pkl', 'rb'))
scaler = pickle.load(open('scaler.pkl', 'rb'))
model_columns = pickle.load(open('model_columns.pkl', 'rb')) 

# === THIS IS THE CORRECTED FUNCTION ===
@app.route('/')
def home():
    # Pass an empty dictionary on initial load
    return render_template('index.html', form_data={})

@app.route('/predict', methods=['POST'])
def predict():
    try:
        raw_data = {
            'age': [float(request.form['age'])],
            'trestbps': [float(request.form['trestbps'])],
            'chol': [float(request.form['chol'])],
            'thalch': [float(request.form['thalch'])],
            'oldpeak': [float(request.form['oldpeak'])],
            'ca': [float(request.form['ca'])],
            'sex': [request.form['sex']],
            'cp': [request.form['cp']],
            'fbs': [request.form['fbs'] == 'True'],
            'restecg': [request.form['restecg']],
            'exang': [request.form['exang'] == 'True'],
            'slope': [request.form['slope']],
            'thal': [request.form['thal']],
        }
        input_df_raw = pd.DataFrame(raw_data)
        input_df_processed = pd.get_dummies(input_df_raw, drop_first=True)
        input_df_aligned = input_df_processed.reindex(columns=model_columns, fill_value=0)
        
        input_scaled = scaler.transform(input_df_aligned)
        prediction = model.predict(input_scaled)
        prediction_proba = model.predict_proba(input_scaled)
        
        if prediction[0] == 1:
            result = "Presence of Heart Disease"
            probability = f"{prediction_proba[0][1]*100:.2f}%"
        else:
            result = "No Presence of Heart Disease"
            probability = f"{prediction_proba[0][0]*100:.2f}%"

        return render_template('index.html', 
                               prediction_text=f'Result: {result} (Confidence: {probability})',
                               form_data=request.form)

    except Exception as e:
        return render_template('index.html', 
                               prediction_text=f'Error: Please check your inputs. Details: {e}',
                               form_data=request.form)

if __name__ == "__main__":
    app.run(debug=True)
