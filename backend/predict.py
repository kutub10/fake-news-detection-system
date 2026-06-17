import os
import joblib
import numpy as np

from preprocess import clean_text

# Paths


BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

MODEL_DIR = os.path.join(
    BASE_DIR,
    "models"
)

# Load Models Once


tfidf = joblib.load(
    os.path.join(
        MODEL_DIR,
        "tfidf_vectorizer.joblib"
    )
)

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

meta_model = joblib.load(
    os.path.join(
        MODEL_DIR,
        "meta_model.joblib"
    )
)


# Helper


def model_score(model, X):

    if hasattr(model, "predict_proba"):

        return model.predict_proba(X)[:, 1]

    elif hasattr(model, "decision_function"):

        score = model.decision_function(X)

        return 1 / (1 + np.exp(-score))

    return model.predict(X).astype(float)


# Prediction Function


def predict_news(news_text):

    cleaned_text = clean_text(
        news_text
    )

    text_vector = tfidf.transform(
        [cleaned_text]
    )

    lr_score = model_score(
        lr,
        text_vector
    )[0]

    nb_score = model_score(
        nb,
        text_vector
    )[0]

    svm_score = model_score(
        svm,
        text_vector
    )[0]

    rf_score = model_score(
        rf,
        text_vector
    )[0]

    meta_input = np.array([[
        lr_score,
        nb_score,
        svm_score,
        rf_score
    ]])

    final_prediction = meta_model.predict(
        meta_input
    )[0]

    return {
        "prediction":
            "FAKE NEWS"
            if final_prediction == 1
            else "REAL NEWS",

        "label":
            int(final_prediction),

        "scores": {
            "Logistic Regression":
                round(float(lr_score), 4),

            "Naive Bayes":
                round(float(nb_score), 4),

            "SVM":
                round(float(svm_score), 4),

            "Random Forest":
                round(float(rf_score), 4)
        }
    }