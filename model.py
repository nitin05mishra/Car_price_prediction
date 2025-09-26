import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor

# Load dataset
df = pd.read_csv("car_data.csv")

# Feature Engineering
df["Car_Age"] = 2025 - df["Year"]
df.drop(["Year", "Car_Name"], axis=1, inplace=True)

# One-hot encoding
df = pd.get_dummies(df, drop_first=True)

X = df.drop("Selling_Price", axis=1)
y = df["Selling_Price"]

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train Model
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Save model and columns
pickle.dump(model, open("car_model.pkl", "wb"))
pickle.dump(X.columns, open("model_columns.pkl", "wb"))

print("✅ Model training completed and saved as car_model.pkl")
