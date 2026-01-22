from flask import Flask, render_template, request
import joblib
import numpy as np
import os

app = Flask(__name__)

# Load model and scaler
model = joblib.load('model/wine_cultivar_model.pkl')
scaler = joblib.load('model/scaler.pkl')

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    features = [
        float(request.form['alcohol']),
        float(request.form['malic_acid']),
        float(request.form['alcalinity_of_ash']),
        float(request.form['magnesium']),
        float(request.form['flavanoids']),
        float(request.form['proline'])
    ]

    final_features = scaler.transform([features])
    prediction = model.predict(final_features)[0]

    result = f"Cultivar {prediction + 1}"

    return render_template('index.html', prediction_text=result)

if __name__ == "__main__":
    app.run(debug=True)
from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

# Load model and scaler
model = joblib.load('model/wine_cultivar_model.pkl')
scaler = joblib.load('model/scaler.pkl')

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    features = [
        float(request.form['alcohol']),
        float(request.form['malic_acid']),
        float(request.form['alcalinity_of_ash']),
        float(request.form['magnesium']),
        float(request.form['flavanoids']),
        float(request.form['proline'])
    ]

    final_features = scaler.transform([features])
    prediction = model.predict(final_features)[0]

    result = f"Cultivar {prediction + 1}"

    return render_template('index.html', prediction_text=result)

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    app.run(host="0.0.0.0", port=port)
