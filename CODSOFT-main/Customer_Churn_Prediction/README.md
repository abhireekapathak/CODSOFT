# Customer Churn Prediction

This is a basic machine learning project for predicting customer churn.

The model takes customer details as input and predicts whether the customer is likely to leave the bank or not.

## About the Project

In this project, I used a customer churn dataset and trained a classification model.  
The dataset contains details like credit score, geography, gender, age, tenure, balance, number of products, credit card status, active member status, and estimated salary.

The data is cleaned, categorical columns are converted into numerical form, and then a Random Forest model is trained to predict churn.

I also made a simple Streamlit app where we can enter customer details and check the prediction.

## What I Used

- Python
- Pandas
- Scikit-learn
- Streamlit
- Joblib

## Steps Done

- Loaded the dataset
- Removed unnecessary columns
- Converted categorical columns into numerical columns
- Split the data into training and testing data
- Scaled the features
- Trained a Random Forest Classifier
- Checked model accuracy and classification report
- Saved the model, scaler, and feature columns
- Created a simple Streamlit app

## Model

I used **Random Forest Classifier** for this project.  
It is useful for classification problems and works well with tabular data.