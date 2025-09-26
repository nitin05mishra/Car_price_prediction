from flask import Flask, render_template, request
import pickle
import numpy as np
import pandas as pd

app = Flask(__name__)

# Load model and columns
model = pickle.load(open("car_model.pkl", "rb"))
model_columns = pickle.load(open("model_columns.pkl", "rb"))

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Form values
        present_price = float(request.form['present_price'])
        kms_driven = int(request.form['kms_driven'])
        owner = int(request.form['owner'])
        year = int(request.form['year'])
        car_age = 2025 - year

        fuel_type = request.form['fuel_type']
        seller_type = request.form['seller_type']
        transmission = request.form['transmission']

        # Create DataFrame with user input
        input_data = pd.DataFrame([[present_price, kms_driven, owner, car_age, fuel_type, seller_type, transmission]],
                                  columns=['Present_Price', 'Kms_Driven', 'Owner', 'Car_Age', 'Fuel_Type', 'Seller_Type', 'Transmission'])

        # One-hot encoding (align with training data)
        input_data = pd.get_dummies(input_data)
        input_data = input_data.reindex(columns=model_columns, fill_value=0)

        # Prediction
        prediction = model.predict(input_data)[0]
        prediction = round(prediction, 2)

        return render_template('result.html', prediction=prediction)

    except Exception as e:
        return f"Error: {e}"

if __name__ == "__main__":
    app.run(debug=True)
