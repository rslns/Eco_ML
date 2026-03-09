import time
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, r2_score
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.svm import SVC, SVR
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from codecarbon import EmissionsTracker


def detect_problem_type(y):
    if y.dtype == "object":
        return "classification"
    elif len(np.unique(y)) <= 10:
        return "classification"
    else:
        return "regression"


def preprocess_data(data, target_column):
    data = data.dropna()

    X = data.drop(columns=[target_column])
    y = data[target_column]

    # Encode categorical columns
    for col in X.select_dtypes(include=["object"]).columns:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col])

    problem_type = detect_problem_type(y)

    if problem_type == "classification" and y.dtype == "object":
        y = LabelEncoder().fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    return X_train, X_test, y_train, y_test, problem_type


def train_models(X_train, X_test, y_train, y_test, problem_type):
    results = []

    if problem_type == "classification":
        models = {
            "Random Forest": RandomForestClassifier(),
            "SVM": SVC(),
            "Logistic Regression": LogisticRegression(max_iter=1000),
            "KNN": KNeighborsClassifier(),
        }
    else:
        models = {
            "Random Forest": RandomForestRegressor(),
            "SVR": SVR(),
            "Linear Regression": LinearRegression(),
            "KNN": KNeighborsRegressor(),
        }

    for name, model in models.items():
        tracker = EmissionsTracker(log_level="error")
        tracker.start()

        start_time = time.time()
        model.fit(X_train, y_train)
        training_time = time.time() - start_time

        emissions = tracker.stop()

        predictions = model.predict(X_test)

        if problem_type == "classification":
            performance = accuracy_score(y_test, predictions)
        else:
            performance = r2_score(y_test, predictions)

        results.append({
            "Model Name": name,
            "Model Object": model,
            "Performance": performance,
            "Training Time": training_time,
            "Carbon Emission (kg CO2)": emissions
        })

    return pd.DataFrame(results)


def calculate_green_score(df, acc_w=0.5, time_w=0.3, carbon_w=0.2):

    df = df.copy()

    df["Perf_norm"] = (df["Performance"] - df["Performance"].min()) / (
        df["Performance"].max() - df["Performance"].min() + 1e-6
    )

    df["Time_norm"] = (df["Training Time"] - df["Training Time"].min()) / (
        df["Training Time"].max() - df["Training Time"].min() + 1e-6
    )

    df["Carbon_norm"] = (df["Carbon Emission (kg CO2)"] - df["Carbon Emission (kg CO2)"].min()) / (
        df["Carbon Emission (kg CO2)"].max() -
        df["Carbon Emission (kg CO2)"].min() + 1e-6
    )

    df["Green Score"] = (
        acc_w * df["Perf_norm"]
        - time_w * df["Time_norm"]
        - carbon_w * df["Carbon_norm"]
    )

    return df.sort_values(by="Green Score", ascending=False)
