import os
import joblib
import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_curve,
    auc
)


# Paths


BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

MODEL_DIR = os.path.join(
    BASE_DIR,
    "models"
)

ANALYSIS_DIR = os.path.join(
    BASE_DIR,
    "analysis"
)

os.makedirs(
    ANALYSIS_DIR,
    exist_ok=True
)


# Load Models


lr = joblib.load(
    os.path.join(MODEL_DIR, "logreg_model.joblib")
)

nb = joblib.load(
    os.path.join(MODEL_DIR, "nb_model.joblib")
)

svm = joblib.load(
    os.path.join(MODEL_DIR, "svm_model.joblib")
)

rf = joblib.load(
    os.path.join(MODEL_DIR, "random_forest_model.joblib")
)

meta_model = joblib.load(
    os.path.join(MODEL_DIR, "meta_model.joblib")
)


# Load Test Data


X_test_vec, y_test = joblib.load(
    os.path.join(MODEL_DIR, "test_data.joblib")
)


# Helper


def model_score(model, X):

    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]

    elif hasattr(model, "decision_function"):
        scores = model.decision_function(X)
        return 1 / (1 + np.exp(-scores))

    return model.predict(X).astype(float)


# Meta Features


meta_X_test = np.column_stack([
    model_score(lr, X_test_vec),
    model_score(nb, X_test_vec),
    model_score(svm, X_test_vec),
    model_score(rf, X_test_vec)
])


# Evaluate Models


models = {
    "LR": lr,
    "NB": nb,
    "SVM": svm,
    "RF": rf
}

results = {}

for name, model in models.items():

    pred = model.predict(X_test_vec)

    acc = accuracy_score(
        y_test,
        pred
    )

    results[name] = acc

    print("\n", "=" * 40)
    print(name)
    print("=" * 40)

    print(
        classification_report(
            y_test,
            pred
        )
    )

    cm = confusion_matrix(
        y_test,
        pred
    )

    plt.figure(figsize=(6,4))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d"
    )

    plt.title(
        f"{name} Confusion Matrix"
    )

    plt.savefig(
        os.path.join(
            ANALYSIS_DIR,
            f"{name}_cm.png"
        )
    )

    plt.close()


# Meta Model


meta_pred = meta_model.predict(
    meta_X_test
)

meta_acc = accuracy_score(
    y_test,
    meta_pred
)

results["META"] = meta_acc

print("\n", "=" * 40)
print("META MODEL")
print("=" * 40)

print(
    classification_report(
        y_test,
        meta_pred
    )
)

cm = confusion_matrix(
    y_test,
    meta_pred
)

plt.figure(figsize=(6,4))

sns.heatmap(
    cm,
    annot=True,
    fmt="d"
)

plt.title(
    "Meta Model Confusion Matrix"
)

plt.savefig(
    os.path.join(
        ANALYSIS_DIR,
        "META_cm.png"
    )
)

plt.close()


# Accuracy Comparison


plt.figure(figsize=(8,5))

plt.bar(
    results.keys(),
    results.values()
)

plt.title(
    "Model Accuracy Comparison"
)

plt.ylabel(
    "Accuracy"
)

plt.savefig(
    os.path.join(
        ANALYSIS_DIR,
        "accuracy_comparison.png"
    )
)

plt.close()


# Save Results CSV


pd.DataFrame(
    {
        "Model": results.keys(),
        "Accuracy": results.values()
    }
).to_csv(
    os.path.join(
        ANALYSIS_DIR,
        "model_results.csv"
    ),
    index=False
)

print("\nEvaluation Complete")