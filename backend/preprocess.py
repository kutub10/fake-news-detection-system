import os
import re
import string
import pandas as pd
import nltk

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer


# Download NLTK resources


try:
    nltk.data.find("tokenizers/punkt")
except LookupError:
    nltk.download("punkt")

try:
    nltk.data.find("corpora/stopwords")
except LookupError:
    nltk.download("stopwords")

try:
    nltk.data.find("corpora/wordnet")
except LookupError:
    nltk.download("wordnet")


# Paths


BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

PROCESSED_DIR = os.path.join(
    BASE_DIR,
    "data",
    "processed"
)

INPUT_FILE = os.path.join(
    PROCESSED_DIR,
    "merged.csv"
)

OUTPUT_FILE = os.path.join(
    PROCESSED_DIR,
    "cleaned.csv"
)


# NLP Tools


stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()


# Cleaning Function


def clean_text(text):

    text = str(text).lower()

    text = re.sub(r"[^a-z0-9\s]", " ", text)

    text = text.translate(
        str.maketrans("", "", string.punctuation)
    )

    tokens = word_tokenize(text)

    tokens = [
        word
        for word in tokens
        if word not in stop_words
    ]

    tokens = [
        lemmatizer.lemmatize(word)
        for word in tokens
    ]

    return " ".join(tokens)


# Main Process


def preprocess_dataset():

    print("Loading merged dataset...")

    df = pd.read_csv(INPUT_FILE)

    print("Rows before cleaning:", len(df))

    df = df.dropna(subset=["news"])

    df["news"] = df["news"].astype(str)

    print("Cleaning text...")

    df["news"] = df["news"].apply(clean_text)

    df = df[
        df["news"].str.strip() != ""
    ]

    df = df.reset_index(drop=True)

    print("Rows after cleaning:", len(df))

    df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print("Saved:", OUTPUT_FILE)

    return df


if __name__ == "__main__":
    preprocess_dataset()