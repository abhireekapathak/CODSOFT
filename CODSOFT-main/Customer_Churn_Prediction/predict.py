from pathlib import Path
import joblib
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "model.pkl"
SCALER_PATH = BASE_DIR / "scaler.pkl"
FEATURE_COLUMNS_PATH = BASE_DIR / "feature_columns.pkl"


def load_artifacts():
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    feature_columns = joblib.load(FEATURE_COLUMNS_PATH)
    return model, scaler, feature_columns


def get_number(prompt, min_value=None, max_value=None, value_type=float):
    while True:
        try:
            value = value_type(input(prompt))

            if min_value is not None and value < min_value:
                print(f"Value should be at least {min_value}.")
                continue

            if max_value is not None and value > max_value:
                print(f"Value should be at most {max_value}.")
                continue

            return value

        except ValueError:
            print("Please enter a valid number.")


def get_choice(prompt, choices):
    choices_lower = [choice.lower() for choice in choices]

    while True:
        value = input(prompt).strip().lower()

        if value in choices_lower:
            return choices[choices_lower.index(value)]

        print(f"Please choose from: {', '.join(choices)}")


def get_customer_details():
    print("\nCustomer Churn Prediction")
    print("-------------------------")

    credit_score = get_number("Credit Score: ", 300, 900, int)
    geography = get_choice("Geography (France/Germany/Spain): ", ["France", "Germany", "Spain"])
    gender = get_choice("Gender (Male/Female): ", ["Male", "Female"])
    age = get_number("Age: ", 18, 100, int)
    tenure = get_number("Tenure: ", 0, 10, int)
    balance = get_number("Balance: ", 0, None, float)
    num_of_products = get_number("Number of Products: ", 1, 4, int)
    has_cr_card = get_choice("Has Credit Card? (Yes/No): ", ["Yes", "No"])
    is_active_member = get_choice("Is Active Member? (Yes/No): ", ["Yes", "No"])
    estimated_salary = get_number("Estimated Salary: ", 0, None, float)

    input_data = pd.DataFrame({
        "CreditScore": [credit_score],
        "Age": [age],
        "Tenure": [tenure],
        "Balance": [balance],
        "NumOfProducts": [num_of_products],
        "HasCrCard": [1 if has_cr_card == "Yes" else 0],
        "IsActiveMember": [1 if is_active_member == "Yes" else 0],
        "EstimatedSalary": [estimated_salary],
        "Geography_Germany": [1 if geography == "Germany" else 0],
        "Geography_Spain": [1 if geography == "Spain" else 0],
        "Gender_Male": [1 if gender == "Male" else 0],
    })

    return input_data


def predict_churn(input_data):
    model, scaler, feature_columns = load_artifacts()

    input_data = input_data.reindex(columns=feature_columns, fill_value=0)
    input_scaled = scaler.transform(input_data)

    prediction = model.predict(input_scaled)[0]
    probability = model.predict_proba(input_scaled)[0][1]

    return prediction, probability


def main():
    input_data = get_customer_details()
    prediction, probability = predict_churn(input_data)

    print("\nPrediction Result")
    print("-----------------")

    if prediction == 1:
        print("The customer is likely to churn.")
    else:
        print("The customer is not likely to churn.")

    print(f"Churn Probability: {probability:.2f}")


if __name__ == "__main__":
    main()
