import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import accuracy_score


# Paths


BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

DATA_DIR = os.path.join(
    BASE_DIR,
    "data",
    "processed"
)

MODEL_DIR = os.path.join(
    BASE_DIR,
    "models"
)

os.makedirs(MODEL_DIR, exist_ok=True)


# Load Dataset


df = pd.read_csv(
    os.path.join(DATA_DIR, "cleaned.csv")
)

X = df["news"]
y = df["label"]

print("Total Samples:", len(df))


# Train / Validation / Test


X_temp, X_test, y_temp, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    stratify=y,
    random_state=42
)

X_train, X_val, y_train, y_val = train_test_split(
    X_temp,
    y_temp,
    test_size=0.125,  # gives 10% overall
    stratify=y_temp,
    random_state=42
)

print("\nDataset Split")
print("Train:", len(X_train))
print("Validation:", len(X_val))
print("Test:", len(X_test))


# TF-IDF


tfidf = TfidfVectorizer(
    max_features=50000,
    ngram_range=(1, 2)
)

X_train_vec = tfidf.fit_transform(X_train)

X_val_vec = tfidf.transform(X_val)

X_test_vec = tfidf.transform(X_test)

joblib.dump(
    tfidf,
    os.path.join(
        MODEL_DIR,
        "tfidf_vectorizer.joblib"
    )
)

print("\nTF-IDF Saved")


# Logistic Regression


print("\nTraining Logistic Regression...")

lr = LogisticRegression(
    max_iter=1000,
    random_state=42
)

lr.fit(
    X_train_vec,
    y_train
)

joblib.dump(
    lr,
    os.path.join(
        MODEL_DIR,
        "logreg_model.joblib"
    )
)


# Naive Bayes


print("Training Naive Bayes...")

nb = MultinomialNB()

nb.fit(
    X_train_vec,
    y_train
)

joblib.dump(
    nb,
    os.path.join(
        MODEL_DIR,
        "nb_model.joblib"
    )
)

# SVM


print("Training SVM...")

svm = LinearSVC(
    max_iter=5000,
    random_state=42
)

svm.fit(
    X_train_vec,
    y_train
)

joblib.dump(
    svm,
    os.path.join(
        MODEL_DIR,
        "svm_model.joblib"
    )
)


# Random Forest


print("Training Random Forest...")

rf = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    n_jobs=-1
)

rf.fit(
    X_train_vec,
    y_train
)

joblib.dump(
    rf,
    os.path.join(
        MODEL_DIR,
        "random_forest_model.joblib"
    )
)


# Quick Evaluation


print("\nModel Accuracies")

for name, model in [
    ("LR", lr),
    ("NB", nb),
    ("SVM", svm),
    ("RF", rf)
]:

    pred = model.predict(X_test_vec)

    acc = accuracy_score(
        y_test,
        pred
    )

    print(
        f"{name}: {acc:.4f}"
    )


# Save Meta Data


joblib.dump(
    (X_val_vec, y_val),
    os.path.join(
        MODEL_DIR,
        "validation_data.joblib"
    )
)

joblib.dump(
    (X_test_vec, y_test),
    os.path.join(
        MODEL_DIR,
        "test_data.joblib"
    )
)

print("\nValidation/Test Saved")
print("Base Model Training Complete")