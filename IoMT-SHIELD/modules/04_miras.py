
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.feature_selection import mutual_info_classif
from sklearn.preprocessing import LabelEncoder

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "step03_acbs_smote"
    / "balanced_data"
)

RESULTS_DIR = (
    PROJECT_ROOT
    / "results"
    / "step04_miras"
)

OUTPUT_DIR = (
    RESULTS_DIR
    / "selected_data"
)

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

RANDOM_STATE = 42
MIN_MI_THRESHOLD = 0.001
CORRELATION_THRESHOLD = 0.95
MAX_ANALYSIS_ROWS = 100_000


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

    keywords = [
        "label",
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

    candidates = []

    for column in columns:

        normalized = normalize_column_name(
            column
        )

        for keyword in keywords:

            if (
                normalized == keyword
                or normalized.endswith("_" + keyword)
                or normalized.startswith(keyword + "_")
            ):

                candidates.append(column)
                break

    for column in candidates:

        if normalize_column_name(column) == "label":
            return column

    for column in candidates:

        if normalize_column_name(column) == "class":
            return column

    if candidates:
        return candidates[0]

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


def encode_target(y):

    encoder = LabelEncoder()

    y_encoded = encoder.fit_transform(
        y.astype(str)
    )

    mapping = pd.DataFrame({

        "encoded_value": range(
            len(encoder.classes_)
        ),

        "original_class": encoder.classes_

    })

    return y_encoded, mapping


def prepare_features(df, label_column):

    X = df.drop(
        columns=[label_column]
    ).copy()

    y = (
        df[label_column]
        .fillna("UNKNOWN")
        .astype(str)
    )

    empty_columns = [
        column
        for column in X.columns
        if X[column].isna().all()
    ]

    if empty_columns:

        X = X.drop(
            columns=empty_columns
        )

        print(
            f"Removed completely empty columns: "
            f"{len(empty_columns):,}"
        )

    numeric_columns = (
        X.select_dtypes(
            include=np.number
        ).columns
    )

    if len(numeric_columns) > 0:

        X[numeric_columns] = (
            X[numeric_columns]
            .replace(
                [np.inf, -np.inf],
                np.nan
            )
        )

    categorical_columns = (
        X.select_dtypes(
            include=[
                "object",
                "category",
                "bool"
            ]
        ).columns
    )

    categorical_encoders = {}

    for column in categorical_columns:

        encoder = LabelEncoder()

        values = (
            X[column]
            .fillna("MISSING")
            .astype(str)
        )

        X[column] = encoder.fit_transform(
            values
        )

        categorical_encoders[column] = encoder

    X = X.apply(
        pd.to_numeric,
        errors="coerce"
    )

    for column in X.columns:

        if X[column].isna().any():

            median_value = X[column].median()

            if pd.isna(median_value):
                median_value = 0.0

            X[column] = X[column].fillna(
                median_value
            )

    return X, y


def remove_constant_features(X):

    print_header("CONSTANT FEATURE SCREENING")

    nunique = X.nunique(
        dropna=False
    )

    constant_columns = (
        nunique[nunique <= 1]
        .index
        .tolist()
    )

    if constant_columns:

        print(
            f"Constant features removed: "
            f"{len(constant_columns):,}"
        )

        X = X.drop(
            columns=constant_columns
        )

    else:

        print("No constant features found.")

    return X, constant_columns


def remove_duplicate_features(X):

    print_header("DUPLICATE FEATURE SCREENING")

    duplicate_columns = []
    columns = list(X.columns)

    for i in range(len(columns)):

        column_i = columns[i]

        if column_i in duplicate_columns:
            continue

        for j in range(i + 1, len(columns)):

            column_j = columns[j]

            if column_j in duplicate_columns:
                continue

            if X[column_i].equals(X[column_j]):

                duplicate_columns.append(column_j)

    if duplicate_columns:

        print(
            f"Duplicate features removed: "
            f"{len(duplicate_columns):,}"
        )

        X = X.drop(
            columns=duplicate_columns
        )

    else:

        print("No duplicate feature columns found.")

    return X, duplicate_columns


def select_analysis_sample(X, y):

    if len(X) <= MAX_ANALYSIS_ROWS:

        return X.copy(), y.copy()

    rng = np.random.default_rng(
        RANDOM_STATE
    )

    indices = rng.choice(
        len(X),
        size=MAX_ANALYSIS_ROWS,
        replace=False
    )

    indices = np.sort(indices)

    return (
        X.iloc[indices].copy(),
        y.iloc[indices].copy()
    )


def calculate_mutual_information(X, y):

    print_header("MUTUAL INFORMATION ANALYSIS")

    X_analysis, y_analysis = select_analysis_sample(
        X,
        y
    )

    y_encoded, label_mapping = encode_target(
        y_analysis
    )

    print(
        f"Rows used for MI analysis: "
        f"{len(X_analysis):,}"
    )

    print(
        f"Features evaluated: "
        f"{X_analysis.shape[1]:,}"
    )

    discrete_mask = []

    for column in X_analysis.columns:

        unique_count = X_analysis[column].nunique()

        if (
            pd.api.types.is_integer_dtype(
                X_analysis[column]
            )
            and unique_count <= 50
        ):

            discrete_mask.append(True)

        else:

            discrete_mask.append(False)

    mi_values = mutual_info_classif(
        X_analysis,
        y_encoded,
        discrete_features=discrete_mask,
        random_state=RANDOM_STATE
    )

    mi_df = pd.DataFrame({

        "feature": X_analysis.columns,

        "mutual_information": mi_values,

        "feature_rank": pd.Series(
            mi_values
        ).rank(
            ascending=False,
            method="min"
        ).astype(int)

    })

    mi_df = mi_df.sort_values(
        "mutual_information",
        ascending=False
    )

    mi_df = mi_df.reset_index(
        drop=True
    )

    mi_path = RESULTS_DIR / "01_mutual_information.csv"

    mi_df.to_csv(
        mi_path,
        index=False
    )

    print(f"Saved: {mi_path}")

    print()
    print("Top mutual-information features:")

    print(
        mi_df.head(20).to_string(
            index=False
        )
    )

    return mi_df, label_mapping


def select_by_mutual_information(X, mi_df):

    print_header("MUTUAL-INFORMATION FEATURE SCREENING")

    mi_map = dict(
        zip(
            mi_df["feature"],
            mi_df["mutual_information"]
        )
    )

    selected = [
        column
        for column in X.columns
        if mi_map.get(column, 0.0) >= MIN_MI_THRESHOLD
    ]

    removed = [
        column
        for column in X.columns
        if column not in selected
    ]

    print(f"MI threshold: {MIN_MI_THRESHOLD}")

    print(
        f"Features before MI screening: "
        f"{len(X.columns):,}"
    )

    print(f"Features retained: {len(selected):,}")
    print(f"Features removed: {len(removed):,}")

    if len(selected) == 0:

        raise RuntimeError(
            "MIRAS removed every feature. "
            "Lower MIN_MI_THRESHOLD."
        )

    return X[selected].copy(), removed


def adaptive_redundancy_screening(X, mi_df):

    print_header("ADAPTIVE REDUNDANCY SCREENING")

    if X.shape[1] <= 1:
        return X.copy(), []

    mi_map = dict(
        zip(
            mi_df["feature"],
            mi_df["mutual_information"]
        )
    )

    print("Calculating feature correlations...")

    correlation = X.corr(
        method="spearman"
    ).abs()

    correlation_path = (
        RESULTS_DIR
        / "02_feature_correlation.csv"
    )

    correlation.to_csv(
        correlation_path
    )

    print(f"Saved: {correlation_path}")

    ordered_features = sorted(
        X.columns,
        key=lambda feature: mi_map.get(feature, 0.0)
    )

    features_to_remove = set()

    for i in range(len(ordered_features)):

        feature_i = ordered_features[i]

        if feature_i in features_to_remove:
            continue

        for j in range(i + 1, len(ordered_features)):

            feature_j = ordered_features[j]

            if feature_j in features_to_remove:
                continue

            correlation_value = correlation.loc[
                feature_i,
                feature_j
            ]

            if pd.isna(correlation_value):
                continue

            if correlation_value >= CORRELATION_THRESHOLD:

                features_to_remove.add(feature_i)
                break

    selected_features = [
        column
        for column in X.columns
        if column not in features_to_remove
    ]

    print(
        f"Correlation threshold: "
        f"{CORRELATION_THRESHOLD}"
    )

    print(
        f"Features before redundancy screening: "
        f"{len(X.columns):,}"
    )

    print(
        f"Redundant features removed: "
        f"{len(features_to_remove):,}"
    )

    print(
        f"Features retained: "
        f"{len(selected_features):,}"
    )

    return (
        X[selected_features].copy(),
        sorted(features_to_remove)
    )


def save_feature_selection_report(
    dataset_name,
    label_column,
    original_features,
    constant_removed,
    duplicate_removed,
    mi_removed,
    redundant_removed,
    final_features
):

    records = []

    constant_set = set(constant_removed)
    duplicate_set = set(duplicate_removed)
    mi_set = set(mi_removed)
    redundant_set = set(redundant_removed)
    final_set = set(final_features)

    for feature in original_features:

        if feature in final_set:

            status = "SELECTED"
            reason = "Retained by MIRAS"

        elif feature in constant_set:

            status = "REMOVED"
            reason = "Constant feature"

        elif feature in duplicate_set:

            status = "REMOVED"
            reason = "Duplicate feature"

        elif feature in mi_set:

            status = "REMOVED"
            reason = "Low mutual information"

        elif feature in redundant_set:

            status = "REMOVED"
            reason = "Highly redundant feature"

        else:

            status = "REMOVED"
            reason = "MIRAS screening"

        records.append({

            "dataset": dataset_name,
            "feature": feature,
            "status": status,
            "reason": reason

        })

    report_df = pd.DataFrame(records)

    path = (
        RESULTS_DIR
        / f"{safe_filename(dataset_name)}"
        "_feature_selection.csv"
    )

    report_df.to_csv(
        path,
        index=False
    )

    return path


def process_dataset(file_path):

    print_header(
        f"MIRAS PROCESSING: {file_path.name}"
    )

    df = load_dataset(file_path)

    label_column = detect_label_column(
        df.columns
    )

    if label_column is None:

        raise ValueError(
            f"No label column detected in {file_path.name}"
        )

    print(f"Detected label column: {label_column}")

    X, y = prepare_features(
        df,
        label_column
    )

    original_features = list(X.columns)
    original_feature_count = len(original_features)

    X, constant_removed = remove_constant_features(X)

    X, duplicate_removed = remove_duplicate_features(X)

    mi_df, label_mapping = calculate_mutual_information(
        X,
        y
    )

    X, mi_removed = select_by_mutual_information(
        X,
        mi_df
    )

    X, redundant_removed = adaptive_redundancy_screening(
        X,
        mi_df
    )

    final_df = X.copy()
    final_df[label_column] = y.values

    final_columns = [
        column
        for column in final_df.columns
        if column != label_column
    ]

    final_df = final_df[
        final_columns + [label_column]
    ]

    output_name = (
        safe_filename(file_path.stem)
        + "_MIRAS.csv"
    )

    output_path = OUTPUT_DIR / output_name

    final_df.to_csv(
        output_path,
        index=False
    )

    print()
    print("MIRAS dataset saved:")
    print(output_path)

    label_mapping_path = (
        RESULTS_DIR
        / f"{safe_filename(file_path.stem)}"
        "_label_mapping.csv"
    )

    label_mapping.to_csv(
        label_mapping_path,
        index=False
    )

    feature_report_path = save_feature_selection_report(
        dataset_name=file_path.stem,
        label_column=label_column,
        original_features=original_features,
        constant_removed=constant_removed,
        duplicate_removed=duplicate_removed,
        mi_removed=mi_removed,
        redundant_removed=redundant_removed,
        final_features=list(X.columns)
    )

    return {

        "dataset": file_path.stem,
        "label_column": label_column,
        "original_rows": len(df),
        "original_features": original_feature_count,
        "constant_removed": len(constant_removed),
        "duplicate_removed": len(duplicate_removed),
        "mi_removed": len(mi_removed),
        "redundant_removed": len(redundant_removed),
        "final_features": X.shape[1],
        "final_rows": len(final_df),

        "output_file": str(
            output_path.relative_to(PROJECT_ROOT)
        ),

        "feature_report": str(
            feature_report_path.relative_to(PROJECT_ROOT)
        )
    }


print_header("STEP 04.1 - FINDING ACBS-SMOTE OUTPUT")

if not INPUT_DIR.exists():

    raise FileNotFoundError(
        "\nModule 03 output directory not found:\n"
        f"{INPUT_DIR}\n\n"
        "Run Module 03 first."
    )

input_files = sorted(
    INPUT_DIR.glob("*_ACBS_SMOTE.csv")
)

if len(input_files) == 0:

    raise FileNotFoundError(
        "\nNo ACBS-SMOTE datasets found in:\n"
        f"{INPUT_DIR}"
    )

print(
    f"ACBS-SMOTE datasets found: "
    f"{len(input_files):,}"
)

for path in input_files:
    print("  -", path.name)


print_header("STEP 04.2 - RUNNING MIRAS")

results = []

for file_path in input_files:

    result = process_dataset(file_path)

    results.append(result)


print_header("STEP 04.3 - SAVING MIRAS SUMMARY")

summary_df = pd.DataFrame(results)

summary_path = RESULTS_DIR / "03_miras_summary.csv"

summary_df.to_csv(
    summary_path,
    index=False
)

print(f"Saved: {summary_path}")


print_header("STEP 04.4 - SAVING FINAL FEATURE LIST")

feature_list_records = []

for file_path in input_files:

    miras_name = (
        safe_filename(file_path.stem)
        + "_MIRAS.csv"
    )

    miras_path = OUTPUT_DIR / miras_name

    if not miras_path.exists():
        continue

    temp_df = pd.read_csv(
        miras_path,
        nrows=1
    )

    label_column = detect_label_column(
        temp_df.columns
    )

    if label_column is None:
        continue

    for position, feature in enumerate(
        [
            column
            for column in temp_df.columns
            if column != label_column
        ],
        start=1
    ):

        feature_list_records.append({

            "dataset": file_path.stem,
            "feature_position": position,
            "feature": feature

        })


feature_list_df = pd.DataFrame(
    feature_list_records
)

feature_list_path = (
    RESULTS_DIR
    / "04_miras_selected_features.csv"
)

feature_list_df.to_csv(
    feature_list_path,
    index=False
)

print(f"Saved: {feature_list_path}")


print_header("STEP 04.5 - GENERATING REPORT")

report_lines = []

report_lines.append("IoMT-SHIELD - MIRAS REPORT")
report_lines.append("=" * 80)
report_lines.append("")
report_lines.append("Method:")
report_lines.append(
    "Mutual-Information Adaptive Redundancy Screening"
)
report_lines.append("")
report_lines.append(
    f"Mutual-information threshold: {MIN_MI_THRESHOLD}"
)
report_lines.append(
    f"Correlation threshold: {CORRELATION_THRESHOLD}"
)
report_lines.append(
    f"Maximum analysis rows: {MAX_ANALYSIS_ROWS:,}"
)
report_lines.append(
    f"Random state: {RANDOM_STATE}"
)
report_lines.append("")
report_lines.append("DATASET RESULTS")
report_lines.append("-" * 80)

for result in results:

    report_lines.append(
        f"Dataset: {result['dataset']}"
    )

    report_lines.append(
        f"Label column: {result['label_column']}"
    )

    report_lines.append(
        f"Rows: {result['final_rows']:,}"
    )

    report_lines.append(
        f"Original features: {result['original_features']:,}"
    )

    report_lines.append(
        f"Constant removed: {result['constant_removed']:,}"
    )

    report_lines.append(
        f"Duplicate removed: {result['duplicate_removed']:,}"
    )

    report_lines.append(
        f"Low-MI removed: {result['mi_removed']:,}"
    )

    report_lines.append(
        f"Redundant removed: {result['redundant_removed']:,}"
    )

    report_lines.append(
        f"Final features: {result['final_features']:,}"
    )

    report_lines.append("")


report_lines.append("METHODOLOGICAL NOTE")
report_lines.append("-" * 80)

report_lines.append(
    "MIRAS evaluates feature relevance using "
    "mutual information with the target."
)

report_lines.append(
    "Highly correlated feature pairs are screened "
    "using absolute Spearman correlation."
)

report_lines.append(
    "When two features are highly redundant, "
    "the feature with lower mutual information "
    "is preferentially removed."
)

report_lines.append(
    "The target column is preserved."
)

report_lines.append(
    "No external or synthetic dataset is introduced "
    "by this module."
)

report_lines.append("")
report_lines.append("OUTPUT DIRECTORY:")
report_lines.append(str(OUTPUT_DIR))

report_path = RESULTS_DIR / "05_miras_report.txt"

with open(
    report_path,
    "w",
    encoding="utf-8"
) as file:

    file.write("\n".join(report_lines))


print_header("MODULE 04 COMPLETED")

print(f"Datasets processed: {len(results):,}")

if len(summary_df) > 0:

    print()

    print(
        summary_df[
            [
                "dataset",
                "original_features",
                "final_features"
            ]
        ].to_string(index=False)
    )

print()
print("MIRAS-selected datasets:")
print(OUTPUT_DIR)

print()
print("Module 04 finished successfully.")

print("=" * 80)
