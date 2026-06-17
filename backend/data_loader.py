import os
import pandas as pd

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

RAW_DIR = os.path.join(
    BASE_DIR,
    "data",
    "raw"
)

PROCESSED_DIR = os.path.join(
    BASE_DIR,
    "data",
    "processed"
)

os.makedirs(PROCESSED_DIR, exist_ok=True)


def load_and_merge():

    print("Loading datasets...")

    file1 = pd.read_csv(
        os.path.join(RAW_DIR, "Fake.csv")
    )

    file1["news"] = (
        file1["title"].astype(str)
        + " "
        + file1["text"].astype(str)
    )

    file1["label"] = 1

    file1 = file1[
        ["news", "label"]
    ]

    file2 = pd.read_csv(
        os.path.join(RAW_DIR, "True.csv")
    )

    file2["news"] = (
        file2["title"].astype(str)
        + " "
        + file2["text"].astype(str)
    )

    file2["label"] = 0

    file2 = file2[
        ["news", "label"]
    ]

    file3 = pd.read_csv(
        os.path.join(
            RAW_DIR,
            "gossipcop_fake.csv"
        )
    )

    file3 = file3.rename(
        columns={"title": "news"}
    )

    file3["label"] = 1

    file3 = file3[
        ["news", "label"]
    ]

    file4 = pd.read_csv(
        os.path.join(
            RAW_DIR,
            "gossipcop_real.csv"
        )
    )

    file4 = file4.rename(
        columns={"title": "news"}
    )

    file4["label"] = 0

    file4 = file4[
        ["news", "label"]
    ]

    file5 = pd.read_csv(
        os.path.join(
            RAW_DIR,
            "politifact_fake.csv"
        )
    )

    file5 = file5.rename(
        columns={"title": "news"}
    )

    file5["label"] = 1

    file5 = file5[
        ["news", "label"]
    ]

    file6 = pd.read_csv(
        os.path.join(
            RAW_DIR,
            "politifact_real.csv"
        )
    )

    file6 = file6.rename(
        columns={"title": "news"}
    )

    file6["label"] = 0

    file6 = file6[
        ["news", "label"]
    ]

    merged = pd.concat(
        [
            file1,
            file2,
            file3,
            file4,
            file5,
            file6
        ],
        ignore_index=True
    )

    merged = merged.sample(
        frac=1,
        random_state=42
    )

    merged = merged.reset_index(
        drop=True
    )

    merged.to_csv(
        os.path.join(
            PROCESSED_DIR,
            "merged.csv"
        ),
        index=False
    )

    print(
        "Merged rows:",
        len(merged)
    )

    return merged


if __name__ == "__main__":
    load_and_merge()