from pathlib import Path
import re
import joblib


BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "model.pkl"
VECTORIZER_PATH = BASE_DIR / "vectorizer.pkl"


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def load_artifacts():
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    return model, vectorizer


def predict_message(message):
    model, vectorizer = load_artifacts()

    cleaned_message = clean_text(message)
    vectorized_message = vectorizer.transform([cleaned_message])

    prediction = model.predict(vectorized_message)[0]

    probability = None
    if hasattr(model, "predict_proba"):
        probability = model.predict_proba(vectorized_message)[0][1]

    return prediction, probability


def main():
    print("\nSpam SMS Detection")
    print("------------------")

    message = input("Enter an SMS message: ").strip()

    if message == "":
        print("Please enter a message first.")
        return

    prediction, probability = predict_message(message)

    print("\nPrediction Result")
    print("-----------------")

    if prediction == 1:
        print("This message is predicted as SPAM.")
    else:
        print("This message is predicted as HAM / Not Spam.")

    if probability is not None:
        print(f"Spam Probability: {probability:.2f}")


if __name__ == "__main__":
    main()
