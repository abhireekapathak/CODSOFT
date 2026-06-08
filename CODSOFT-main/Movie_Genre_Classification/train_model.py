import pandas as pd
import re
import joblib

from sklearn.preprocessing import LabelEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def load_train_data(file_path):
    data = []

    with open(file_path, "r", encoding="utf-8") as file:
        for line in file:
            parts = line.strip().split(" ::: ")

            if len(parts) == 4:
                movie_id, title, genre, description = parts
                data.append([movie_id, title, genre, description])

    return pd.DataFrame(data, columns=["id", "title", "genre", "description"])

def load_test_data(file_path):
    data = []

    with open(file_path, "r", encoding="utf-8") as file:
        for line in file:
            parts = line.strip().split(" ::: ")

            if len(parts) == 3:
                movie_id, title, description = parts
                data.append([movie_id, title, description])

    return pd.DataFrame(data, columns=["id", "title", "description"])


def load_test_solution(file_path):
    data = []

    with open(file_path, "r", encoding="utf-8") as file:
        for line in file:
            parts = line.strip().split(" ::: ")

            if len(parts) == 4:
                movie_id, title, genre, description = parts
                data.append([movie_id, title, genre, description])

    return pd.DataFrame(data, columns=["id", "title", "actual_genre", "description"])

train_df = load_train_data("data/train_data.txt")
test_df = load_test_data("data/test_data.txt")
solution_df = load_test_solution("data/test_data_solution.txt")

print("Training data shape:", train_df.shape)
print("Test data shape:", test_df.shape)
print("Solution data shape:", solution_df.shape)

train_df["description"] = train_df["description"].apply(clean_text)
test_df["description"] = test_df["description"].apply(clean_text)

label_encoder = LabelEncoder()
y_train = label_encoder.fit_transform(train_df["genre"])

vectorizer = TfidfVectorizer(
    stop_words="english",
    max_features=10000,
    ngram_range=(1, 2)
)

X_train = vectorizer.fit_transform(train_df["description"])
X_test = vectorizer.transform(test_df["description"])

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

test_predictions_encoded = model.predict(X_test)
test_predictions = label_encoder.inverse_transform(test_predictions_encoded)

test_df["predicted_genre"] = test_predictions

results_df = test_df.merge(
    solution_df[["id", "actual_genre"]],
    on="id",
    how="inner"
)

accuracy = accuracy_score(results_df["actual_genre"], results_df["predicted_genre"])

print("\nMovie Genre Classification Model Evaluation")
print(f"Test Accuracy: {accuracy:.4f}")

print("\nClassification Report:")
print(classification_report(
    results_df["actual_genre"],
    results_df["predicted_genre"],
    zero_division=0
))

print("\nConfusion Matrix:")
print(confusion_matrix(
    results_df["actual_genre"],
    results_df["predicted_genre"]
))

results_df[["id", "title", "actual_genre", "predicted_genre"]].to_csv(
    "predictions.csv",
    index=False
)

joblib.dump(model, "model.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")
joblib.dump(label_encoder, "label_encoder.pkl")