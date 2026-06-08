# Movie Genre Classification

This is a machine learning project for predicting the genre of a movie based on its plot description.

The model is trained on movie descriptions and their genres, and then tested on a separate test dataset. It uses TF-IDF to convert the movie descriptions into numerical features and Logistic Regression to classify the genre.

## About the Project

In this project, I used the given movie genre dataset which contains movie titles, genres, and descriptions.

The training file contains the movie genre along with the description, so it is used for training the model.
The test file contains movie descriptions, and the solution file is used to compare the predicted genres with the actual genres.

The main goal of this project is to understand how text classification works using machine learning.

## What I Used

* Python
* Pandas
* Scikit-learn
* Joblib
* TF-IDF Vectorizer
* Logistic Regression

## Steps Done

* Loaded the training data
* Loaded the test data
* Loaded the test solution file
* Cleaned the movie descriptions
* Converted genres into numerical labels
* Converted text descriptions using TF-IDF
* Trained a Logistic Regression model
* Predicted genres for the test dataset
* Compared predictions with actual genres
* Printed accuracy, classification report, and confusion matrix
* Saved the model, vectorizer, and label encoder
* Saved final predictions in a CSV file

## Model

I used **Logistic Regression** for this project.

It is a simple and effective model for text classification problems. Since the input data is text, I used **TF-IDF Vectorizer** before training the model.

## Output

After running the script, it shows:

* Test accuracy
* Classification report
* Confusion matrix

It also creates a `predictions.csv` file which contains:

```text
id
title
actual_genre
predicted_genre
```

## Conclusion

This project helped me understand how movie descriptions can be used for genre prediction. It was useful for practicing text preprocessing, TF-IDF vectorization, Logistic Regression, model evaluation, and working with separate train and test datasets.
