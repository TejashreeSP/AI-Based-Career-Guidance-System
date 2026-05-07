import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split

def load_and_process():
    # Step 1: Load cleaned data
    df = pd.read_csv("jobs_clean.csv")

    # Step 2: Convert text to numbers
    cv = CountVectorizer()
    X = cv.fit_transform(df["skills"])

    # Step 3: Target
    y = df["job_role"]

    # Step 4: Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    return X_train, X_test, y_train, y_test, cv