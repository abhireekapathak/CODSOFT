import re
import joblib

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")
label_encoder = joblib.load("label_encoder.pkl")

description = input("Enter movie plot description: ")

cleaned_description = clean_text(description)
description_vector = vectorizer.transform([cleaned_description])

prediction_encoded = model.predict(description_vector)
prediction = label_encoder.inverse_transform(prediction_encoded)

print("\nPredicted Genre:", prediction[0])