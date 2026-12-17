
from pathlib import Path
import warnings

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import f1_score

from xgboost import XGBClassifier
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier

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
    / "step08_adaptive_ensemble"
)

MODEL_DIR = OUTPUT_DIR / "models"

MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True
)

RANDOM_STATE = 42

SAMPLE_SIZE = 100000

TEST_SIZE = 0.20

VALIDATION_SIZE = 0.20

ESTIMATORS = 50


def load_data():

    print("Loading ST-TabTransformer embeddings...")

    files = sorted(
        INPUT_DIR.glob("*_STT_embeddings.csv")
    )

    if not files:

        raise FileNotFoundError(
            "ST-TabTransformer embeddings not found."
        )

    df = pd.read_csv(
        files[0],
        low_memory=False
    )

    print("Embedding data loaded.")

    return df


def prepare_data(df):

    print("Preparing data...")

    label_column = "label"

    if label_column not in df.columns:

        raise ValueError(
            "Label column not found."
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

    y_text = (
        df[label_column]
        .astype(str)
        .str.strip()
    )

    encoder = LabelEncoder()

    y = encoder.fit_transform(y_text)

    return X, y, encoder


def get_sample(X, y):

    if len(X) <= SAMPLE_SIZE:

        print("Using actual dataset...")

        return X, y

    print("Selecting actual data sample...")

    X_sample, _, y_sample, _ = train_test_split(
        X,
        y,
        train_size=SAMPLE_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

    print("Actual data sample selected.")

    return (
        X_sample.reset_index(drop=True),
        np.asarray(y_sample)
    )


def train_ensemble(X, y, encoder):

    print()
    print("Preparing training and validation data...")

    (
        X_train_val,
        X_test,
        y_train_val,
        y_test
    ) = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

    (
        X_train,
        X_val,
        y_train,
        y_val
    ) = train_test_split(
        X_train_val,
        y_train_val,
        test_size=VALIDATION_SIZE,
        random_state=RANDOM_STATE,
        stratify=y_train_val
    )

    n_classes = len(encoder.classes_)

    print("Training XGBoost...")

    if n_classes > 2:

        xgb_model = XGBClassifier(
            n_estimators=ESTIMATORS,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="multi:softprob",
            num_class=n_classes,
            eval_metric="mlogloss",
            random_state=RANDOM_STATE,
            n_jobs=1,
            tree_method="hist"
        )

    else:

        xgb_model = XGBClassifier(
            n_estimators=ESTIMATORS,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=1,
            tree_method="hist"
        )

    xgb_model.fit(
        X_train,
        y_train
    )

    xgb_val_pred = xgb_model.predict(X_val)

    xgb_f1 = f1_score(
        y_val,
        xgb_val_pred,
        average="macro",
        zero_division=0
    )

    print("Training CatBoost...")

    cat_model = CatBoostClassifier(
        iterations=ESTIMATORS,
        depth=6,
        learning_rate=0.05,
        loss_function=(
            "MultiClass"
            if n_classes > 2
            else "Logloss"
        ),
        random_seed=RANDOM_STATE,
        verbose=False,
        allow_writing_files=False,
        thread_count=1
    )

    cat_model.fit(
        X_train,
        y_train
    )

    cat_val_pred = cat_model.predict(X_val)

    cat_val_pred = np.asarray(
        cat_val_pred
    ).reshape(-1).astype(int)

    cat_f1 = f1_score(
        y_val,
        cat_val_pred,
        average="macro",
        zero_division=0
    )

    print("Training LightGBM...")

    lgbm_model = LGBMClassifier(
        n_estimators=ESTIMATORS,
        learning_rate=0.05,
        num_leaves=31,
        max_depth=-1,
        objective=(
            "multiclass"
            if n_classes > 2
            else "binary"
        ),
        random_state=RANDOM_STATE,
        n_jobs=1,
        verbosity=-1
    )

    lgbm_model.fit(
        X_train,
        y_train
    )

    lgbm_val_pred = lgbm_model.predict(X_val)

    lgbm_f1 = f1_score(
        y_val,
        lgbm_val_pred,
        average="macro",
        zero_division=0
    )

    print("Calculating adaptive ensemble weights...")

    scores = np.array([
        xgb_f1,
        cat_f1,
        lgbm_f1
    ])

    scores = np.maximum(
        scores,
        1e-8
    )

    weights = scores / scores.sum()

    print("Saving ensemble models...")

    joblib.dump(
        xgb_model,
        MODEL_DIR / "xgboost_model.joblib"
    )

    joblib.dump(
        cat_model,
        MODEL_DIR / "catboost_model.joblib"
    )

    joblib.dump(
        lgbm_model,
        MODEL_DIR / "lightgbm_model.joblib"
    )

    joblib.dump(
        encoder,
        MODEL_DIR / "label_encoder.joblib"
    )

    joblib.dump(
        weights,
        MODEL_DIR / "adaptive_weights.joblib"
    )

    print("Adaptive ensemble completed.")


def main():

    print()
    print("=" * 60)
    print("MODULE 08 - ADAPTIVE ENSEMBLE")
    print("=" * 60)

    df = load_data()

    X, y, encoder = prepare_data(df)

    X, y = get_sample(X, y)

    train_ensemble(
        X,
        y,
        encoder
    )

    print()
    print("=" * 60)
    print("MODULE 08 COMPLETED")


if __name__ == "__main__":
    main()
