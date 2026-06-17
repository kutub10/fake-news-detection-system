import os
import joblib
import numpy as np

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


# Paths


BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

MODEL_DIR = os.path.join(
    BASE_DIR,
    "models"
)


# Load Models


lr = joblib.load(
    os.path.join(
        MODEL_DIR,
        "logreg_model.joblib"
    )
)

nb = joblib.load(
    os.path.join(
        MODEL_DIR,
        "nb_model.joblib"
    )
)

svm = joblib.load(
    os.path.join(
        MODEL_DIR,
        "svm_model.joblib"
    )
)

rf = joblib.load(
    os.path.join(
        MODEL_DIR,
        "random_forest_model.joblib"
    )
)


# Load Validation Data


X_val_vec, y_val = joblib.load(
    os.path.join(
        MODEL_DIR,
        "validation_data.joblib"
    )
)


# Helper Function


def model_score(model, X):

    if hasattr(model, "predict_proba"):

        return model.predict_proba(X)[:, 1]

    elif hasattr(model, "decision_function"):

        scores = model.decision_function(X)

        return 1 / (1 + np.exp(-scores))

    return model.predict(X).astype(float)


# Create Meta Features


meta_X = np.column_stack([

    model_score(lr, X_val_vec),

    model_score(nb, X_val_vec),

    model_score(svm, X_val_vec),

    model_score(rf, X_val_vec)

])

meta_y = y_val

print("Meta Feature Shape:")
print(meta_X.shape)


# Train Meta Model


meta_model = LogisticRegression(
    max_iter=1000,
    random_state=42
)

meta_model.fit(
    meta_X,
    meta_y
)

# Save Meta Model


joblib.dump(
    meta_model,
    os.path.join(
        MODEL_DIR,
        "meta_model.joblib"
    )
)

print("Meta Model Saved")


# Quick Validation Accuracy


pred = meta_model.predict(meta_X)

acc = accuracy_score(
    meta_y,
    pred
)

print(
    "Meta Validation Accuracy:",
    round(acc, 4)
)