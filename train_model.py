import pandas as pd
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 1. Load dataset
data = pd.read_csv("data/utility_data.csv")

# 2. Select input and output columns
X = data[[
    "Temperature",
    "Residents",
    "Appliance_Usage_Hours"
]]

y = data["Electricity_Usage"]

# 3. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 4. Create machine learning model
model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

# 5. Train model
model.fit(X_train, y_train)

# 6. Make predictions
predictions = model.predict(X_test)

# 7. Evaluate model
mae = mean_absolute_error(y_test, predictions)
mse = mean_squared_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

print("Model Training Completed!")
print("--------------------------")
print("Mean Absolute Error:", mae)
print("Mean Squared Error:", mse)
print("R2 Score:", r2)

# 8. Save trained model
os.makedirs("data/models", exist_ok=True)

joblib.dump( model, "data/models/utility_usage_model.pkl")

print("Model saved successfully!")