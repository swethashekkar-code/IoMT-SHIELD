
from pathlib import Path
import warnings

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

import joblib

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "step06_st_tabtransformer"
    / "embeddings"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "step07_hierarchical_detection"
)

MODEL_DIR = OUTPUT_DIR / "models"

MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True
)

RANDOM_STATE = 42

TRAIN_SAMPLE_SIZE = 100000

TEST_SIZE = 0.20

N_ESTIMATORS = 50

BENIGN_KEYWORDS = [
    "benign",
    "normal",
    "legitimate"
]


def find_label(df):

    for column in df.columns:

        if str(column).lower().strip() == "label":
            return column

    for column in df.columns:

        name = str(column).lower()

        if (
            "label" in name
            or "class" in name
            or "attack" in name
        ):
            return column

    return None


def find_benign_labels(labels):

    benign = []

    for label in labels:

        text = str(label).lower()

        for keyword in BENIGN_KEYWORDS:

            if keyword in text:

                benign.append(label)

                break

    return benign


def load_data():

    print("Loading ST-TabTransformer embeddings...")

    files = sorted(
        INPUT_DIR.glob("*_STT_embeddings.csv")
    )

    if not files:

        raise FileNotFoundError(
            "ST-TabTransformer embedding file not found."
        )

    file_path = files[0]

    df = pd.read_csv(
        file_path,
        low_memory=False
    )

    print("Embedding data loaded.")

    return df


def prepare_data(df):

    label_column = find_label(df)

    if label_column is None:

        raise ValueError(
            "Label column not found."
        )

    df[label_column] = (
        df[label_column]
        .astype(str)
        .str.strip()
    )

    feature_columns = [
        column
        for column in df.columns
        if str(column).startswith("STT_EMB_")
    ]

    if not feature_columns:

        raise ValueError(
            "STT embedding columns not found."
        )

    X = df[
        feature_columns
    ].astype(np.float32)

    X = X.replace(
        [np.inf, -np.inf],
        np.nan
    )

    X = X.fillna(0)

    y = df[label_column]

    return X, y, label_column


def get_sample(X, y):

    if len(X) <= TRAIN_SAMPLE_SIZE:

        print(
            "Using all actual observations..."
        )

        return X, y

    print(
        "Selecting actual data sample..."
    )

    X_sample, _, y_sample, _ = train_test_split(
        X,
        y,
        train_size=TRAIN_SAMPLE_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

    print(
        "Actual data sample selected."
    )

    return (
        X_sample.reset_index(drop=True),
        y_sample.reset_index(drop=True)
    )


def stage1_binary(
    X,
    y,
    label_column
):

    print()
    print("Stage 1: Benign vs Malicious")
    print("Preparing data...")

    labels = y.unique()

    benign_labels = find_benign_labels(labels)

    if not benign_labels:

        raise ValueError(
            "No benign label found."
        )

    binary_y = np.where(
        y.isin(benign_labels),
        0,
        1
    )

    (
        X_train,
        X_test,
        y_train,
        y_test
    ) = train_test_split(
        X,
        binary_y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=binary_y
    )

    print("Training Stage 1...")

    model = RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=1
    )

    model.fit(
        X_train,
        y_train
    )

    print("Stage 1 completed.")

    model_path = (
        MODEL_DIR
        / "stage1_binary_random_forest.joblib"
    )

    joblib.dump(
        model,
        model_path
    )

    return model, benign_labels


def stage2_multiclass(
    X,
    y,
    benign_labels
):

    print()
    print("Stage 2: Attack Type Classification")
    print("Preparing malicious traffic...")

    malicious_mask = ~y.isin(benign_labels)

    X_malicious = X[
        malicious_mask
    ].reset_index(drop=True)

    y_malicious = y[
        malicious_mask
    ].reset_index(drop=True)

    encoder = LabelEncoder()

    encoded_y = encoder.fit_transform(y_malicious)

    (
        X_train,
        X_test,
        y_train,
        y_test
    ) = train_test_split(
        X_malicious,
        encoded_y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=encoded_y
    )

    print("Training Stage 2...")

    model = RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=1
    )

    model.fit(
        X_train,
        y_train
    )

    print("Stage 2 completed.")

    model_path = (
        MODEL_DIR
        / "stage2_multiclass_random_forest.joblib"
    )

    joblib.dump(
        model,
        model_path
    )

    encoder_path = (
        MODEL_DIR
        / "stage2_attack_label_encoder.joblib"
    )

    joblib.dump(
        encoder,
        encoder_path
    )

    return model


def main():

    print()
    print("=" * 60)
    print("MODULE 07 - HIERARCHICAL DETECTION")
    print("=" * 60)

    df = load_data()

    print("Preparing embedding data...")

    X, y, label_column = prepare_data(df)

    X, y = get_sample(X, y)

    (
        stage1_model,
        benign_labels
    ) = stage1_binary(
        X,
        y,
        label_column
    )

    stage2_model = stage2_multiclass(
        X,
        y,
        benign_labels
    )

    print()
    print("=" * 60)
    print("MODULE 07 COMPLETED")
    print("=" * 60)

    print("Stage 1 model saved.")
    print("Stage 2 model saved.")
    print("Ready for Module 08.")


if __name__ == "__main__":
    main()
