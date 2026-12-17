
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, matthews_corrcoef, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_DIR = PROJECT_ROOT / "results" / "step04_miras" / "selected_data"
RESULTS_DIR = PROJECT_ROOT / "results" / "step05_arpo"
OUTPUT_DIR = RESULTS_DIR / "selected_data"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

POPULATION_SIZE = 12
MAX_ITERATIONS = 20

EVALUATOR_TREES = 20
EVALUATOR_MAX_DEPTH = 10

ARPO_SAMPLE_SIZE = 100000
EVALUATION_SIZE = 0.20

MIN_FEATURES = 2
MAX_FEATURE_RATIO = 0.80

WEIGHT_F1 = 0.35
WEIGHT_MCC = 0.30
WEIGHT_FPR = 0.20
WEIGHT_FEATURES = 0.15

INITIAL_EXPLORATION = 1.0
FINAL_EXPLORATION = 0.10


def print_header(title):

    print()
    print("=" * 80)
    print(title)
    print("=" * 80)


def normalize_column_name(column_name):

    return (
        str(column_name)
        .strip()
        .lower()
        .replace(" ", "_")
        .replace("-", "_")
        .replace(".", "_")
    )


def detect_label_column(columns):

    for column in columns:

        if normalize_column_name(column) == "label":
            return column

    keywords = [
        "class",
        "attack_type",
        "attacktype",
        "attack",
        "category",
        "target",
        "traffic_type",
        "traffic_class",
        "type"
    ]

    for column in columns:

        name = normalize_column_name(column)

        for keyword in keywords:

            if (
                name == keyword
                or name.startswith(keyword + "_")
                or name.endswith("_" + keyword)
            ):

                return column

    return None


def safe_filename(name):

    return (
        str(name)
        .replace("/", "_")
        .replace("\\", "_")
        .replace(":", "_")
        .replace("*", "_")
        .replace("?", "_")
        .replace('"', "_")
        .replace("<", "_")
        .replace(">", "_")
        .replace("|", "_")
    )


def load_dataset(file_path):

    print()
    print(f"Loading: {file_path.name}")

    df = pd.read_csv(
        file_path,
        low_memory=False
    )

    print(f"Rows    : {len(df):,}")
    print(f"Columns : {len(df.columns):,}")

    return df


def prepare_dataset(df, label_column):

    X = df.drop(
        columns=[label_column]
    ).copy()

    y = (
        df[label_column]
        .fillna("UNKNOWN")
        .astype(str)
    )

    for column in X.columns:

        X[column] = pd.to_numeric(
            X[column],
            errors="coerce"
        )

    X = X.replace(
        [np.inf, -np.inf],
        np.nan
    )

    for column in X.columns:

        if X[column].isna().any():

            median_value = X[column].median()

            if pd.isna(median_value):
                median_value = 0.0

            X[column] = X[column].fillna(
                median_value
            )

    target_encoder = LabelEncoder()

    y_encoded = target_encoder.fit_transform(y)

    return X, y_encoded, target_encoder


def create_arpo_sample(X, y):

    print_header("ARPO SEARCH DATA")

    total_rows = len(X)

    if total_rows <= ARPO_SAMPLE_SIZE:

        print(
            f"Using all {total_rows:,} actual rows."
        )

        return X.reset_index(drop=True), y

    X_sample, _, y_sample, _ = train_test_split(
        X,
        y,
        train_size=ARPO_SAMPLE_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

    X_sample = X_sample.reset_index(drop=True)
    y_sample = np.asarray(y_sample)

    print(f"Full dataset rows : {total_rows:,}")
    print(f"ARPO search rows   : {len(X_sample):,}")
    print("Only actual dataset observations are used.")

    return X_sample, y_sample


def create_evaluation_split(X, y):

    X_train, X_eval, y_train, y_eval = train_test_split(
        X,
        y,
        test_size=EVALUATION_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

    print(f"ARPO training rows   : {len(X_train):,}")
    print(f"ARPO evaluation rows : {len(X_eval):,}")

    return X_train, X_eval, y_train, y_eval


def calculate_fpr(y_true, y_pred):

    labels = np.unique(
        np.concatenate([y_true, y_pred])
    )

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=labels
    )

    values = []

    for i in range(len(labels)):

        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        tn = cm.sum() - tp - fp - fn

        denominator = fp + tn

        if denominator > 0:
            values.append(fp / denominator)

    if len(values) == 0:
        return 0.0

    return float(np.mean(values))


def evaluate_feature_subset(
    mask,
    X_train,
    X_eval,
    y_train,
    y_eval
):

    selected_indices = np.where(mask == 1)[0]

    if len(selected_indices) < MIN_FEATURES:

        return {
            "fitness": -1e9,
            "macro_f1": 0.0,
            "mcc": -1.0,
            "fpr": 1.0,
            "feature_ratio": 1.0,
            "selected_count": 0
        }

    selected_columns = X_train.columns[selected_indices]

    classifier = RandomForestClassifier(
        n_estimators=EVALUATOR_TREES,
        max_depth=EVALUATOR_MAX_DEPTH,
        random_state=RANDOM_STATE,
        n_jobs=1,
        class_weight="balanced_subsample"
    )

    try:

        classifier.fit(
            X_train[selected_columns],
            y_train
        )

        y_pred = classifier.predict(
            X_eval[selected_columns]
        )

    except Exception:

        return {
            "fitness": -1e9,
            "macro_f1": 0.0,
            "mcc": -1.0,
            "fpr": 1.0,
            "feature_ratio": 1.0,
            "selected_count": len(selected_indices)
        }

    macro_f1 = f1_score(
        y_eval,
        y_pred,
        average="macro",
        zero_division=0
    )

    try:
        mcc = matthews_corrcoef(y_eval, y_pred)
    except Exception:
        mcc = 0.0

    if np.isnan(mcc):
        mcc = 0.0

    fpr = calculate_fpr(y_eval, y_pred)

    feature_ratio = len(selected_indices) / len(mask)

    normalized_mcc = (mcc + 1.0) / 2.0

    fitness = (
        WEIGHT_F1 * macro_f1
        + WEIGHT_MCC * normalized_mcc
        - WEIGHT_FPR * fpr
        - WEIGHT_FEATURES * feature_ratio
    )

    return {
        "fitness": float(fitness),
        "macro_f1": float(macro_f1),
        "mcc": float(mcc),
        "fpr": float(fpr),
        "feature_ratio": float(feature_ratio),
        "selected_count": int(len(selected_indices))
    }


def initialize_population(n_features, rng):

    population = []

    max_features = max(
        MIN_FEATURES,
        int(n_features * MAX_FEATURE_RATIO)
    )

    for _ in range(POPULATION_SIZE):

        mask = np.zeros(
            n_features,
            dtype=np.int8
        )

        count = rng.integers(
            MIN_FEATURES,
            max_features + 1
        )

        indices = rng.choice(
            n_features,
            size=count,
            replace=False
        )

        mask[indices] = 1
        population.append(mask)

    return np.array(population)


def repair_mask(mask, rng):

    mask = mask.astype(np.int8)

    while mask.sum() < MIN_FEATURES:

        zero_indices = np.where(mask == 0)[0]

        if len(zero_indices) == 0:
            break

        mask[rng.choice(zero_indices)] = 1

    return mask


def update_red_panda_position(
    current,
    best,
    exploration,
    rng
):

    new_position = current.copy()
    n_features = len(current)

    for i in range(n_features):

        if current[i] != best[i]:

            probability = (
                0.35 + 0.55 * (1.0 - exploration)
            )

            if rng.random() < probability:
                new_position[i] = best[i]

        elif rng.random() < (0.05 * exploration):

            new_position[i] = 1 - new_position[i]

    mutation_probability = 0.08 * exploration

    for i in range(n_features):

        if rng.random() < mutation_probability:
            new_position[i] = 1 - new_position[i]

    return repair_mask(new_position, rng)


def run_arpo(
    X_train,
    X_eval,
    y_train,
    y_eval
):

    print_header("ARPO FEATURE OPTIMIZATION")

    n_features = X_train.shape[1]

    print(f"Features available : {n_features}")
    print(f"Population size    : {POPULATION_SIZE}")
    print(f"Iterations         : {MAX_ITERATIONS}")

    rng = np.random.default_rng(RANDOM_STATE)

    population = initialize_population(
        n_features,
        rng
    )

    history = []

    print()
    print("Evaluating initial population...")

    population_metrics = []

    for i in range(POPULATION_SIZE):

        metrics = evaluate_feature_subset(
            population[i],
            X_train,
            X_eval,
            y_train,
            y_eval
        )

        population_metrics.append(metrics)

        history.append({
            "iteration": 0,
            "candidate": i + 1,
            **metrics
        })

        print(
            f"Candidate {i + 1:02d}/"
            f"{POPULATION_SIZE} | "
            f"Fitness={metrics['fitness']:.4f}"
        )

    best_index = int(
        np.argmax([x["fitness"] for x in population_metrics])
    )

    best_mask = population[best_index].copy()
    best_metrics = population_metrics[best_index].copy()

    for iteration in range(1, MAX_ITERATIONS + 1):

        progress = iteration / MAX_ITERATIONS

        exploration = (
            INITIAL_EXPLORATION
            - (INITIAL_EXPLORATION - FINAL_EXPLORATION) * progress
        )

        for i in range(POPULATION_SIZE):

            new_position = update_red_panda_position(
                population[i],
                best_mask,
                exploration,
                rng
            )

            metrics = evaluate_feature_subset(
                new_position,
                X_train,
                X_eval,
                y_train,
                y_eval
            )

            history.append({
                "iteration": iteration,
                "candidate": i + 1,
                **metrics
            })

            if metrics["fitness"] > population_metrics[i]["fitness"]:

                population[i] = new_position
                population_metrics[i] = metrics

            if metrics["fitness"] > best_metrics["fitness"]:

                best_mask = new_position.copy()
                best_metrics = metrics.copy()

        print(
            f"Iteration {iteration:02d}/"
            f"{MAX_ITERATIONS} | "
            f"Fitness={best_metrics['fitness']:.4f} | "
            f"Macro-F1={best_metrics['macro_f1']:.4f} | "
            f"MCC={best_metrics['mcc']:.4f} | "
            f"FPR={best_metrics['fpr']:.4f} | "
            f"Features={best_metrics['selected_count']}"
        )

    history_df = pd.DataFrame(history)

    history_path = RESULTS_DIR / "01_arpo_optimization_history.csv"

    history_df.to_csv(
        history_path,
        index=False
    )

    return best_mask, best_metrics, history_df


def process_dataset(file_path):

    print_header(f"ARPO PROCESSING: {file_path.name}")

    df = load_dataset(file_path)

    label_column = detect_label_column(df.columns)

    if label_column is None:
        raise ValueError("Label column not found.")

    print(f"Detected label column: {label_column}")

    X, y, target_encoder = prepare_dataset(
        df,
        label_column
    )

    original_features = list(X.columns)

    print(
        f"Features entering ARPO: {len(original_features)}"
    )

    X_sample, y_sample = create_arpo_sample(X, y)

    X_train, X_eval, y_train, y_eval = create_evaluation_split(
        X_sample,
        y_sample
    )

    best_mask, best_metrics, history_df = run_arpo(
        X_train,
        X_eval,
        y_train,
        y_eval
    )

    selected_indices = np.where(best_mask == 1)[0]

    selected_features = [
        original_features[i]
        for i in selected_indices
    ]

    print()
    print("Selected features:")

    for i, feature in enumerate(selected_features, 1):
        print(f"{i:02d}. {feature}")

    feature_list_path = (
        RESULTS_DIR
        / f"{safe_filename(file_path.stem)}"
        "_selected_features.csv"
    )

    pd.DataFrame({
        "feature_position": range(
            1,
            len(selected_features) + 1
        ),
        "feature": selected_features
    }).to_csv(
        feature_list_path,
        index=False
    )

    print()
    print("Saving selected features from full dataset...")

    output_df = df[selected_features + [label_column]].copy()

    output_path = (
        OUTPUT_DIR
        / f"{safe_filename(file_path.stem)}"
        "_ARPO.csv"
    )

    output_df.to_csv(
        output_path,
        index=False
    )

    print(f"Saved: {output_path}")

    target_mapping_path = (
        RESULTS_DIR
        / f"{safe_filename(file_path.stem)}"
        "_target_mapping.csv"
    )

    pd.DataFrame({
        "encoded_value": range(len(target_encoder.classes_)),
        "original_class": target_encoder.classes_
    }).to_csv(
        target_mapping_path,
        index=False
    )

    return {
        "dataset": file_path.stem,
        "rows": len(df),
        "original_features": len(original_features),
        "selected_features": len(selected_features),
        "feature_reduction": len(original_features) - len(selected_features),
        "reduction_percentage": (
            (len(original_features) - len(selected_features))
            / len(original_features)
            * 100
        ),
        "fitness": best_metrics["fitness"],
        "macro_f1": best_metrics["macro_f1"],
        "mcc": best_metrics["mcc"],
        "fpr": best_metrics["fpr"],
        "output_file": str(output_path.relative_to(PROJECT_ROOT))
    }


print_header("STEP 05.1 - FINDING MIRAS OUTPUT")

if not INPUT_DIR.exists():

    raise FileNotFoundError(
        f"MIRAS output directory not found:\n{INPUT_DIR}"
    )

input_files = sorted(
    INPUT_DIR.glob("*_MIRAS.csv")
)

if not input_files:

    raise FileNotFoundError(
        f"No MIRAS dataset found in:\n{INPUT_DIR}"
    )

print(f"MIRAS datasets found: {len(input_files)}")

for path in input_files:
    print(" -", path.name)


print_header("STEP 05.2 - RUNNING ARPO")

results = []

for file_path in input_files:

    results.append(
        process_dataset(file_path)
    )


summary_df = pd.DataFrame(results)

summary_path = RESULTS_DIR / "02_arpo_summary.csv"

summary_df.to_csv(
    summary_path,
    index=False
)


report_path = RESULTS_DIR / "03_arpo_report.txt"

with open(
    report_path,
    "w",
    encoding="utf-8"
) as f:

    f.write("IoMT-SHIELD - ARPO REPORT\n")
    f.write("=" * 70 + "\n\n")
    f.write("Method: Adaptive Red Panda Optimization\n")
    f.write(f"Population size: {POPULATION_SIZE}\n")
    f.write(f"Iterations: {MAX_ITERATIONS}\n")
    f.write(f"ARPO actual-data sample: {ARPO_SAMPLE_SIZE:,}\n")
    f.write(f"Evaluator trees: {EVALUATOR_TREES}\n")
    f.write(f"Evaluator max depth: {EVALUATOR_MAX_DEPTH}\n\n")

    f.write("Objective weights:\n")
    f.write(f"Macro-F1 = {WEIGHT_F1}\n")
    f.write(f"MCC      = {WEIGHT_MCC}\n")
    f.write(f"FPR      = {WEIGHT_FPR}\n")
    f.write(f"Features = {WEIGHT_FEATURES}\n\n")

    for result in results:

        f.write(f"Dataset: {result['dataset']}\n")
        f.write(f"Rows: {result['rows']:,}\n")
        f.write(f"Original features: {result['original_features']}\n")
        f.write(f"Selected features: {result['selected_features']}\n")
        f.write(f"Feature reduction: {result['reduction_percentage']:.2f}%\n")
        f.write(f"Fitness: {result['fitness']:.6f}\n")
        f.write(f"Macro-F1: {result['macro_f1']:.6f}\n")
        f.write(f"MCC: {result['mcc']:.6f}\n")
        f.write(f"FPR: {result['fpr']:.6f}\n\n")

    f.write(
        "ARPO uses actual observations from the MIRAS dataset "
        "for feature-subset optimization. No dummy or synthetic "
        "evaluation data is generated.\n"
    )


print_header("MODULE 05 COMPLETED")

print(f"Datasets processed: {len(results)}")

if len(summary_df) > 0:

    print()

    print(
        summary_df[
            [
                "dataset",
                "original_features",
                "selected_features",
                "reduction_percentage",
                "macro_f1",
                "mcc",
                "fpr"
            ]
        ].to_string(index=False)
    )

print()
print("ARPO selected datasets:")
print(OUTPUT_DIR)

print()
print("Module 05 finished successfully.")
print("=" * 80)
