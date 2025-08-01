from flask import Flask, request, render_template
import joblib
import numpy as np

app = Flask(__name__)
model = joblib.load("centroid_model.pkl")

@app.route('/')
def home():
    return render_template("index.html")

@app.route('/predict', methods=['POST'])
def predict():
    try:
        features = [float(request.form[f]) for f in ['sepal_length', 'sepal_width', 'petal_length', 'petal_width']]
        cluster = model.predict([features])[0]
        return render_template("index.html", prediction=f"Predicted Cluster: {cluster}")
    except:
        return render_template("index.html", prediction="Invalid input. Please enter valid numbers.")

if __name__ == "__main__":
    app.run(debug=True)
