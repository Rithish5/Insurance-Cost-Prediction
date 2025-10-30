import pandas as pd
import os

def load_data(file_path):
    df = pd.read_csv(file_path)
    # Inspect
    print("Initial shape:", df.shape)
    print(df.head())
    # Handle categorical columns: sex, smoker, region
    df = pd.get_dummies(df, columns=['sex','smoker','region'], drop_first=True)
    # Check for missing values
    print("Missing values:\n", df.isnull().sum())
    # Optional: feature scaling for numerical features if needed (bmi, age, children)
    return df
