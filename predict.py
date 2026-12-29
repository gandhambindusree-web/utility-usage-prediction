# ------------------------------------------
# PROJECT: UTILITY USAGE PREDICTOR
# FILE: predict.py
# ------------------------------------------

# 1. Import required libraries

import pandas as pd
import os
import joblib


# 2. Set project paths

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_PATH = os.path.join(
    BASE_DIR, "data", "utility_data.csv"
)

MODEL_PATH = os.path.join(
    BASE_DIR, "data", "models",
    "utility_usage_model.pkl"
)


# 3. Load trained model

print("-----------------------------------")
print("     UTILITY USAGE PREDICTOR")
print("-----------------------------------")

print("\nLoading trained model...")

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        "Trained model not found. "
        "Please run train_model.py first."
    )

model = joblib.load(MODEL_PATH)

print("Model loaded successfully!")


# 4. Load dataset to identify input columns

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(
        "Dataset not found at: " + DATA_PATH
    )

df = pd.read_csv(DATA_PATH)

TARGET_COLUMN = "Electricity_Usage"

if TARGET_COLUMN not in df.columns:
    raise ValueError(
        f"Target column '{TARGET_COLUMN}' not found."
    )

# Input features (excluding target column)
X = df.drop(columns=[TARGET_COLUMN,"Date"])

# Identify numerical and categorical columns
numeric_features = X.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_features = X.select_dtypes(
    include=["object", "category", "bool"]
).columns.tolist()


# 5. Get input from user

print("\nEnter the utility details below:")

input_data = {}

for column in X.columns:

    if column in numeric_features:

        while True:
            try:
                value = float(
                    input(f"Enter {column}: ")
                )
                input_data[column] = value
                break

            except ValueError:
                print("Please enter a valid number.")

    else:

        value = input(
            f"Enter {column}: "
        )

        input_data[column] = value


# 6. Convert input into DataFrame

input_df = pd.DataFrame(
    [input_data],
    columns=X.columns
)

print("\nInput data:")
print(input_df)


# 7. Make prediction

print("\nPredicting utility usage...")

prediction = model.predict(input_df)


# 8. Display prediction result

print("\n-----------------------------------")
print("       PREDICTION RESULT")
print("-----------------------------------")

print(
    f"Predicted Utility Usage: "
    f"{prediction[0]:.2f}"
)

print("-----------------------------------")

print("\nPrediction completed successfully!")