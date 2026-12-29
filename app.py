"""Utility Usage Prediction Tool: a menu-driven console app."""
import os
from datetime import datetime

import pandas as pd
from sklearn.linear_model import LinearRegression

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "utility_data.csv")
FEATURES = ["Temperature", "Residents", "Appliance_Usage_Hours"]
TARGET = "Electricity_Usage"


def load_data():
    return pd.read_csv(DATA_PATH)


def ask_number(label, low, high):
    """Keep asking until the user types a number in the allowed range."""
    while True:
        try:
            value = float(input(f"{label}: "))
            if low <= value <= high:
                return int(value) if value.is_integer() else value
            print(f"Enter a value from {low} to {high}.")
        except ValueError:
            print("Invalid input. Please enter a number.")


def ask_date():
    while True:
        text = input("Date (YYYY-MM-DD): ").strip()
        try:
            return datetime.strptime(text, "%Y-%m-%d").strftime("%Y-%m-%d")
        except ValueError:
            print("Invalid date. Example: 2026-01-11")


def ask_features():
    return {
        "Temperature": ask_number("Temperature", -50, 60),
        "Residents": ask_number("Residents", 1, 50),
        "Appliance_Usage_Hours": ask_number("Appliance usage hours", 0, 24),
    }


def view_data():
    print(load_data().to_string(index=False))


def add_data():
    df = load_data()
    date = ask_date()
    if date in df["Date"].values:
        print("This date already exists. Use the update option.")
        return
    row = {"Date": date, **ask_features()}
    row[TARGET] = ask_number("Electricity usage", 0, 100000)
    df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    df.to_csv(DATA_PATH, index=False)
    print("Record added.")


def update_data():
    df = load_data()
    date = ask_date()
    match = df["Date"] == date
    if not match.any():
        print("No record found for that date.")
        return
    values = ask_features()
    values[TARGET] = ask_number("Electricity usage", 0, 100000)
    for column, value in values.items():
        df[column] = df[column].astype(float)
        df.loc[match, column] = value
    df.to_csv(DATA_PATH, index=False)
    print("Record updated.")


def predict_usage():
    # Train on the latest CSV data, so new records are included.
    df = load_data().dropna(subset=FEATURES + [TARGET])
    model = LinearRegression().fit(df[FEATURES], df[TARGET])
    result = model.predict(pd.DataFrame([ask_features()]))[0]
    print(f"Predicted electricity usage: {max(result, 0):.2f}")


def main():
    actions = {"1": view_data, "2": add_data, "3": update_data, "4": predict_usage}
    while True:
        print("\n=== UTILITY USAGE PREDICTOR ===")
        print("1. View data\n2. Add data\n3. Update data\n4. Predict usage\n5. Exit")
        try:
            choice = input("Choose (1-5): ").strip()
            if choice == "5":
                break
            if choice in actions:
                actions[choice]()
            else:
                print("Please choose a number from 1 to 5.")
        except FileNotFoundError:
            print("Data file not found:", DATA_PATH)
        except PermissionError:
            print("Close the CSV file in other programs and try again.")
        except (KeyboardInterrupt, EOFError):
            break
        except Exception as error:
            print("Something went wrong:", error)
    print("Goodbye!")


if __name__ == "__main__":
    main()