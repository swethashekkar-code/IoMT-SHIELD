import os

os.environ["LOKY_MAX_CPU_COUNT"] = "1"
os.environ["JOBLIB_MULTIPROCESSING"] = "0"

from pathlib import Path
import sys
import time
import warnings

import numpy as np
import pandas as pd

from sklearn.neighbors import NearestNeighbors

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"

STEP02_DIR = RESULTS_DIR / "step02_traffic_quality"
STEP03_DIR = RESULTS_DIR / "step03_acbs_smote"

BALANCED_DIR = STEP03_DIR / "balanced_data"

STEP03_DIR.mkdir(parents=True, exist_ok=True)
BALANCED_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
CHUNK_SIZE = 100_000

TARGET_RATIO = 0.50

N_NEIGHBORS = 5
BOUNDARY_THRESHOLD = 0.40
BOUNDARY_WEIGHT = 3.0

BOUNDARY_SAMPLES_PER_CLASS = 5_000
MAX_BOUNDARY_REFERENCE = 50_000

MAX_MINORITY_POOL_PER_CLASS = 100_000

SYNTH_NEIGHBORS = 5
SYNTHETIC_BATCH_SIZE = 50_000
KNN_QUERY_BATCH_SIZE = 1_000


def header(title):
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)


def normalize_column_name(column):
    return (
        str(column)
        .strip()
        .lower()
        .replace(" ", "_")
        .replace("-", "_")
    )


def find_training_dataset():
    header("STEP 03.1 - LOCATING ACTUAL CICIoMT2024 TRAINING DATA")

    if not DATA_DIR.exists():
        raise FileNotFoundError(
            f"Data directory not found:\n{DATA_DIR}"
        )

    csv_files = sorted(DATA_DIR.rglob("*.csv"))

    if not csv_files:
        raise FileNotFoundError(
            f"No CSV files found in:\n{DATA_DIR}"
        )

    print("\nDatasets detected:")

    for file_path in csv_files:
        print("   ", file_path)

    train_files = [
        file_path
        for file_path in csv_files
        if "train" in file_path.stem.lower()
    ]

    if not train_files:
        raise FileNotFoundError(
            "Training CSV could not be identified."
        )

    training_file = train_files[0]

    print("\nTraining dataset selected:")
    print(training_file)

    return training_file


def check_module02_output():
    header("STEP 03.2 - CHECKING MODULE 02 OUTPUT")

    if not STEP02_DIR.exists():
        print("\nModule 02 output directory does not exist.")
        print("Module 03 will process the actual training dataset directly.")
        return None

    csv_files = sorted(STEP02_DIR.rglob("*.csv"))

    train_candidates = [
        file_path
        for file_path in csv_files
        if "train" in file_path.stem.lower()
    ]

    if train_candidates:
        print("\nModule 02 refined training dataset found:")
        print(train_candidates[0])
        return train_candidates[0]

    print("\nNo refined Module 02 training dataset found.")
    print("Actual training data will be processed directly.")

    return None


def detect_label_column(training_file):
    sample = pd.read_csv(training_file, nrows=5)
    columns = list(sample.columns)

    normalized = {
        normalize_column_name(col): col
        for col in columns
    }

    preferred = [
        "label",
        "labels",
        "attack",
        "attack_type",
        "attacktype",
        "class",
        "target",
        "category",
        "traffic_type",
        "traffic"
    ]

    for name in preferred:
        if name in normalized:
            return normalized[name]

    keywords = [
        "label",
        "attack",
        "class",
        "target",
        "category",
        "traffic"
    ]

    for column in columns:
        name = normalize_column_name(column)

        if any(keyword in name for keyword in keywords):
            return column

    object_columns = (
        sample
        .select_dtypes(include=["object", "category"])
        .columns
        .tolist()
    )

    if len(object_columns) == 1:
        return object_columns[0]

    raise ValueError("Unable to identify label column.")


def inspect_dataset(training_file, label_column):
    header("STEP 03.3 - MEMORY-SAFE DATASET INSPECTION")

    print(f"Dataset   : {training_file}")
    print(f"Chunk size: {CHUNK_SIZE:,}")

    total_rows = 0
    class_counts = {}
    feature_columns = None
    constant_candidates = {}

    start = time.time()

    for chunk_number, chunk in enumerate(
        pd.read_csv(
            training_file,
            chunksize=CHUNK_SIZE,
            low_memory=False
        ),
        start=1
    ):
        total_rows += len(chunk)

        if feature_columns is None:
            feature_columns = [
                col for col in chunk.columns
                if col != label_column
            ]

            numeric_columns = (
                chunk[feature_columns]
                .select_dtypes(include=[np.number])
                .columns
                .tolist()
            )

            constant_candidates = {
                col: None for col in numeric_columns
            }

        counts = chunk[label_column].value_counts(dropna=False)

        for label, count in counts.items():
            key = str(label)
            class_counts[key] = (
                class_counts.get(key, 0) + int(count)
            )

        for column in list(constant_candidates.keys()):
            if constant_candidates[column] is False:
                continue

            values = chunk[column].dropna()

            if len(values) == 0:
                continue

            unique_values = values.unique()

            if len(unique_values) > 1:
                constant_candidates[column] = False
            elif constant_candidates[column] is None:
                constant_candidates[column] = unique_values[0]

        if chunk_number % 10 == 0:
            print(f"Processed {total_rows:,} rows...")

    constant_columns = [
        column
        for column, value in constant_candidates.items()
        if value is not False
    ]

    class_distribution = pd.Series(class_counts).sort_values(
        ascending=False
    )

    elapsed = time.time() - start

    print(f"\nTotal rows : {total_rows:,}")
    print(f"Features   : {len(feature_columns):,}")
    print(f"Constant   : {len(constant_columns):,}")

    print("\nConstant features:")

    for column in constant_columns:
        print(f"   {column}")

    print("\nClass distribution:")
    print(class_distribution)
    print(f"\nInspection time: {elapsed:.2f} seconds")

    return (
        total_rows,
        class_distribution,
        feature_columns,
        constant_columns
    )


def collect_minority_samples(
    training_file,
    label_column,
    minority_classes,
    feature_columns,
    constant_columns
):
    header("STEP 03.4 - COLLECTING ACTUAL MINORITY OBSERVATIONS")

    usable_features = [
        col for col in feature_columns
        if col not in constant_columns
    ]

    print(f"Usable features: {len(usable_features):,}")
    print(f"Maximum pool/class: {MAX_MINORITY_POOL_PER_CLASS:,}")

    rng = np.random.default_rng(RANDOM_STATE)

    pools = {
        str(cls): []
        for cls in minority_classes
    }

    counts_seen = {
        str(cls): 0
        for cls in minority_classes
    }

    for chunk in pd.read_csv(
        training_file,
        chunksize=CHUNK_SIZE,
        low_memory=False
    ):
        labels = chunk[label_column].astype(str)

        for minority_class in minority_classes:
            key = str(minority_class)
            mask = labels == key

            if not mask.any():
                continue

            class_chunk = chunk.loc[
                mask,
                usable_features
            ].copy()

            if class_chunk.empty:
                continue

            for column in usable_features:
                values = pd.to_numeric(
                    class_chunk[column],
                    errors="coerce"
                )

                values = values.replace(
                    [np.inf, -np.inf],
                    np.nan
                )

                class_chunk[column] = values.fillna(0.0)

            values = class_chunk.to_numpy(dtype=np.float32)

            for row in values:
                counts_seen[key] += 1
                current_size = len(pools[key])

                if current_size < MAX_MINORITY_POOL_PER_CLASS:
                    pools[key].append(row)
                else:
                    replacement = rng.integers(
                        0,
                        counts_seen[key]
                    )

                    if replacement < MAX_MINORITY_POOL_PER_CLASS:
                        pools[key][replacement] = row

    final_pools = {}

    for key, rows in pools.items():
        if rows:
            final_pools[key] = np.asarray(
                rows,
                dtype=np.float32
            )
        else:
            final_pools[key] = np.empty(
                (0, len(usable_features)),
                dtype=np.float32
            )

        print(
            f"Class {key}: {len(final_pools[key]):,} "
            f"actual observations retained from {counts_seen[key]:,}"
        )

    return final_pools, usable_features


def build_boundary_reference(minority_pools):
    header("STEP 03.5A - BUILDING ACTUAL-DATA BOUNDARY REFERENCE")

    rng = np.random.default_rng(RANDOM_STATE)

    selected_arrays = []
    selected_labels = []

    class_keys = list(minority_pools.keys())

    for key in class_keys:
        values = minority_pools[key]

        if len(values) == 0:
            continue

        sample_size = min(
            BOUNDARY_SAMPLES_PER_CLASS,
            len(values)
        )

        if len(values) > sample_size:
            indices = rng.choice(
                len(values),
                size=sample_size,
                replace=False
            )

            selected = values[indices]
        else:
            selected = values

        selected_arrays.append(selected)
        selected_labels.extend([key] * len(selected))

        print(
            f"Class {key}: {len(selected):,} "
            f"actual boundary-reference observations"
        )

    if not selected_arrays:
        raise RuntimeError("Unable to build boundary reference.")

    reference = np.vstack(selected_arrays)
    labels = np.asarray(selected_labels)

    if len(reference) > MAX_BOUNDARY_REFERENCE:
        indices = rng.choice(
            len(reference),
            size=MAX_BOUNDARY_REFERENCE,
            replace=False
        )

        reference = reference[indices]
        labels = labels[indices]

    print("\nTotal actual observations in boundary reference:")
    print(f"{len(reference):,}")

    return reference, labels


def detect_boundaries_for_class(
    minority_class,
    minority_pool,
    boundary_reference,
    boundary_labels
):
    if len(minority_pool) < 2:
        return np.array([], dtype=np.int32)

    rng = np.random.default_rng(RANDOM_STATE)

    analysis_size = min(
        BOUNDARY_SAMPLES_PER_CLASS,
        len(minority_pool)
    )

    if len(minority_pool) > analysis_size:
        analysis_indices = rng.choice(
            len(minority_pool),
            size=analysis_size,
            replace=False
        )

        analysis_pool = minority_pool[analysis_indices]
    else:
        analysis_indices = np.arange(len(minority_pool))
        analysis_pool = minority_pool

    n_neighbors = min(
        N_NEIGHBORS + 1,
        len(boundary_reference)
    )

    nn = NearestNeighbors(
        n_neighbors=n_neighbors,
        metric="euclidean",
        n_jobs=1
    )

    nn.fit(boundary_reference)

    boundary_local = []
    minority_key = str(minority_class)

    for start in range(
        0,
        len(analysis_pool),
        KNN_QUERY_BATCH_SIZE
    ):
        end = min(
            start + KNN_QUERY_BATCH_SIZE,
            len(analysis_pool)
        )

        query = analysis_pool[start:end]

        _, neighbour_indices = nn.kneighbors(query)

        neighbour_labels = boundary_labels[neighbour_indices]

        for row_number in range(len(query)):
            labels = neighbour_labels[row_number]

            different = np.sum(labels != minority_key)
            different_ratio = different / n_neighbors

            if different_ratio >= BOUNDARY_THRESHOLD:
                boundary_local.append(
                    analysis_indices[start + row_number]
                )

    return np.asarray(boundary_local, dtype=np.int32)


def precompute_minority_neighbors(minority_pool):
    n_samples = len(minority_pool)

    if n_samples < 2:
        return np.empty((n_samples, 0), dtype=np.int32)

    n_neighbors = min(
        SYNTH_NEIGHBORS + 1,
        n_samples
    )

    nn = NearestNeighbors(
        n_neighbors=n_neighbors,
        metric="euclidean",
        n_jobs=1
    )

    nn.fit(minority_pool)

    neighbour_matrix = np.empty(
        (n_samples, n_neighbors - 1),
        dtype=np.int32
    )

    for start in range(
        0,
        n_samples,
        KNN_QUERY_BATCH_SIZE
    ):
        end = min(
            start + KNN_QUERY_BATCH_SIZE,
            n_samples
        )

        query = minority_pool[start:end]

        _, indices = nn.kneighbors(query)

        neighbour_matrix[start:end] = indices[:, 1:].astype(
            np.int32
        )

    return neighbour_matrix


def generate_synthetic_samples_fast(
    minority_pool,
    boundary_indices,
    required_count,
    rng
):
    if required_count <= 0 or len(minority_pool) < 2:
        return np.empty(
            (0, minority_pool.shape[1]),
            dtype=np.float32
        )

    print("Precomputing minority nearest neighbours...")

    neighbour_matrix = precompute_minority_neighbors(
        minority_pool
    )

    print("Nearest-neighbour matrix ready.")

    weights = np.ones(
        len(minority_pool),
        dtype=np.float64
    )

    if len(boundary_indices) > 0:
        valid_boundary = boundary_indices[
            boundary_indices < len(minority_pool)
        ]

        weights[valid_boundary] = BOUNDARY_WEIGHT

    weights /= weights.sum()

    synthetic = np.empty(
        (required_count, minority_pool.shape[1]),
        dtype=np.float32
    )

    generated = 0
    neighbour_count = neighbour_matrix.shape[1]

    while generated < required_count:
        batch_size = min(
            SYNTHETIC_BATCH_SIZE,
            required_count - generated
        )

        base_indices = rng.choice(
            len(minority_pool),
            size=batch_size,
            replace=True,
            p=weights
        )

        random_positions = rng.integers(
            0,
            neighbour_count,
            size=batch_size
        )

        neighbour_indices = neighbour_matrix[
            base_indices,
            random_positions
        ]

        base_vectors = minority_pool[base_indices]
        neighbour_vectors = minority_pool[neighbour_indices]

        alpha = rng.random(batch_size).astype(np.float32)
        alpha = alpha.reshape(-1, 1)

        batch = (
            base_vectors
            + alpha * (neighbour_vectors - base_vectors)
        )

        synthetic[
            generated:generated + batch_size
        ] = batch.astype(np.float32)

        generated += batch_size

        if (
            generated % 100_000 < batch_size
            or generated == required_count
        ):
            print(
                f"Generated {generated:,}/{required_count:,}"
            )

    return synthetic


def write_refined_original_data(
    training_file,
    output_file,
    label_column,
    usable_features
):
    header("STEP 03.7 - WRITING ACTUAL TRAINING OBSERVATIONS")

    first_write = True
    total_written = 0

    output_columns = usable_features + [label_column]

    for chunk_number, chunk in enumerate(
        pd.read_csv(
            training_file,
            chunksize=CHUNK_SIZE,
            low_memory=False
        ),
        start=1
    ):
        chunk = chunk[output_columns].copy()

        for column in usable_features:
            values = pd.to_numeric(
                chunk[column],
                errors="coerce"
            )

            values = values.replace(
                [np.inf, -np.inf],
                np.nan
            )

            chunk[column] = values.fillna(0.0).astype(np.float32)

        chunk = chunk[chunk[label_column].notna()]

        if chunk.empty:
            continue

        chunk = chunk.drop_duplicates()

        chunk.to_csv(
            output_file,
            mode="w" if first_write else "a",
            header=first_write,
            index=False
        )

        first_write = False
        total_written += len(chunk)

        if chunk_number % 10 == 0:
            print(f"Original rows written: {total_written:,}")

    return total_written


def append_synthetic_data(
    output_file,
    synthetic_by_class,
    label_column,
    feature_columns
):
    header("STEP 03.8 - APPENDING ACBS-SMOTE OBSERVATIONS")

    total_added = 0

    for class_key, synthetic_matrix in synthetic_by_class.items():
        if len(synthetic_matrix) == 0:
            continue

        for start in range(
            0,
            len(synthetic_matrix),
            CHUNK_SIZE
        ):
            end = min(
                start + CHUNK_SIZE,
                len(synthetic_matrix)
            )

            batch = synthetic_matrix[start:end]

            synthetic_df = pd.DataFrame(
                batch,
                columns=feature_columns
            )

            synthetic_df[label_column] = class_key

            synthetic_df.to_csv(
                output_file,
                mode="a",
                header=False,
                index=False
            )

            total_added += len(synthetic_df)

        print(
            f"Class {class_key}: {len(synthetic_matrix):,} "
            f"synthetic observations appended."
        )

    return total_added


def main():
    start_time = time.time()

    header("MODULE 03 - ADAPTIVE CLASS-BOUNDARY SMOTE")

    print("Optimized ACBS-SMOTE implementation.")
    print("Actual CICIoMT2024 data only.")
    print("No dummy source data is used.")
    print("Controlled actual-data boundary reference enabled.")
    print(f"Boundary samples/class: {BOUNDARY_SAMPLES_PER_CLASS:,}")
    print(f"Maximum boundary reference: {MAX_BOUNDARY_REFERENCE:,}")

    module02_file = check_module02_output()

    if module02_file is not None:
        training_file = module02_file
    else:
        training_file = find_training_dataset()

    header("STEP 03.3 - IDENTIFYING LABEL COLUMN")

    label_column = detect_label_column(training_file)

    print(f"Label column: {label_column}")

    (
        total_rows,
        class_distribution,
        feature_columns,
        constant_columns
    ) = inspect_dataset(
        training_file,
        label_column
    )

    majority_count = int(class_distribution.max())
    median_count = float(class_distribution.median())

    minority_classes = [
        cls
        for cls, count in class_distribution.items()
        if count < median_count
    ]

    if not minority_classes:
        minority_classes = [
            cls
            for cls, count in class_distribution.items()
            if count < majority_count
        ]

    print("\nMinority classes:")

    for cls in minority_classes:
        print(f"   {cls}")

    target_count = max(
        1,
        int(majority_count * TARGET_RATIO)
    )

    print(f"\nMajority count: {majority_count:,}")
    print(f"Target count: {target_count:,}")

    (
        minority_pools,
        usable_features
    ) = collect_minority_samples(
        training_file,
        label_column,
        minority_classes,
        feature_columns,
        constant_columns
    )

    (
        boundary_reference,
        boundary_labels
    ) = build_boundary_reference(minority_pools)

    header("STEP 03.5B - ADAPTIVE CLASS-BOUNDARY ANALYSIS")

    boundary_indices_by_class = {}

    for minority_class in minority_classes:
        key = str(minority_class)

        pool = minority_pools[key]

        boundaries = detect_boundaries_for_class(
            minority_class,
            pool,
            boundary_reference,
            boundary_labels
        )

        boundary_indices_by_class[key] = boundaries

        print(
            f"Class {key}: {len(boundaries):,} "
            f"boundary observations"
        )

    header("STEP 03.6 - FAST ACBS-SMOTE GENERATION")

    print("KNN is precomputed once per class.")
    print("Synthetic observations are generated in vectorized batches.")

    rng = np.random.default_rng(RANDOM_STATE)

    synthetic_by_class = {}
    statistics = []

    for minority_class in minority_classes:
        key = str(minority_class)

        original_count = int(
            class_distribution[minority_class]
        )

        required_count = target_count - original_count

        if required_count <= 0:
            synthetic_by_class[key] = np.empty(
                (0, len(usable_features)),
                dtype=np.float32
            )

            statistics.append({
                "dataset": training_file.stem,
                "class": key,
                "original_count": original_count,
                "target_count": target_count,
                "synthetic_count": 0,
                "boundary_samples": len(boundary_indices_by_class[key]),
                "final_count": original_count
            })

            continue

        pool = minority_pools[key]

        print("\n" + "-" * 70)
        print(f"Class: {key}")
        print(f"Actual observations : {original_count:,}")
        print(f"Pool retained       : {len(pool):,}")
        print(
            f"Boundary observations: "
            f"{len(boundary_indices_by_class[key]):,}"
        )
        print(f"Required synthetic  : {required_count:,}")

        class_start = time.time()

        synthetic = generate_synthetic_samples_fast(
            pool,
            boundary_indices_by_class[key],
            required_count,
            rng
        )

        class_time = time.time() - class_start

        synthetic_by_class[key] = synthetic

        print(f"Synthetic generated : {len(synthetic):,}")
        print(f"Generation time     : {class_time:.2f} seconds")

        statistics.append({
            "dataset": training_file.stem,
            "class": key,
            "original_count": original_count,
            "target_count": target_count,
            "synthetic_count": len(synthetic),
            "boundary_samples": len(boundary_indices_by_class[key]),
            "final_count": original_count + len(synthetic)
        })

    header("STEP 03.7 - CREATING FINAL ACBS-SMOTE DATASET")

    output_file = (
        BALANCED_DIR /
        f"{training_file.stem}_ACBS_SMOTE.csv"
    )

    if output_file.exists():
        output_file.unlink()

    original_written = write_refined_original_data(
        training_file,
        output_file,
        label_column,
        usable_features
    )

    synthetic_written = append_synthetic_data(
        output_file,
        synthetic_by_class,
        label_column,
        usable_features
    )

    final_rows = original_written + synthetic_written

    statistics_df = pd.DataFrame(statistics)

    statistics_df.to_csv(
        STEP03_DIR / "01_acbs_smote_class_statistics.csv",
        index=False
    )

    distribution_records = []

    for cls in class_distribution.index:
        key = str(cls)

        original_count = int(class_distribution[cls])

        matching = statistics_df[
            statistics_df["class"].astype(str) == key
        ]

        synthetic_count = 0

        if not matching.empty:
            synthetic_count = int(
                matching.iloc[0]["synthetic_count"]
            )

        distribution_records.append({
            "dataset": training_file.stem,
            "class": key,
            "original_count": original_count,
            "synthetic_count": synthetic_count,
            "final_count": original_count + synthetic_count
        })

    distribution_df = pd.DataFrame(distribution_records)

    distribution_df.to_csv(
        STEP03_DIR / "02_acbs_smote_distribution.csv",
        index=False
    )

    summary = pd.DataFrame([{
        "dataset": training_file.stem,
        "source_file": str(training_file),
        "output_file": str(output_file),
        "label_column": label_column,
        "original_rows": original_written,
        "synthetic_rows": synthetic_written,
        "final_rows": final_rows,
        "original_features": len(feature_columns),
        "constant_features_removed": len(constant_columns),
        "final_features": len(usable_features),
        "number_of_classes": len(class_distribution),
        "target_ratio": TARGET_RATIO,
        "nearest_neighbors": N_NEIGHBORS,
        "boundary_threshold": BOUNDARY_THRESHOLD,
        "boundary_weight": BOUNDARY_WEIGHT,
        "boundary_samples_per_class": BOUNDARY_SAMPLES_PER_CLASS,
        "maximum_boundary_reference": MAX_BOUNDARY_REFERENCE,
        "synthetic_neighbors": SYNTH_NEIGHBORS,
        "synthetic_batch_size": SYNTHETIC_BATCH_SIZE,
        "knn_query_batch_size": KNN_QUERY_BATCH_SIZE,
        "random_state": RANDOM_STATE,
        "chunk_size": CHUNK_SIZE
    }])

    summary.to_csv(
        STEP03_DIR / "03_acbs_smote_summary.csv",
        index=False
    )

    elapsed = time.time() - start_time

    report_file = STEP03_DIR / "04_acbs_smote_report.txt"

    with open(
        report_file,
        "w",
        encoding="utf-8"
    ) as report:
        report.write("=" * 80 + "\n")
        report.write("MODULE 03 - ADAPTIVE CLASS-BOUNDARY SMOTE\n")
        report.write("=" * 80 + "\n\n")

        report.write("Dataset:\n")
        report.write(f"{training_file}\n\n")

        report.write("Label column:\n")
        report.write(f"{label_column}\n\n")

        report.write("Actual-data ACBS-SMOTE implementation.\n")
        report.write("No dummy source data was used.\n")
        report.write(
            "Boundary reference was constructed from actual training observations.\n"
        )
        report.write("Vectorized SMOTE generation was used.\n\n")

        report.write("Parameters:\n")
        report.write(f"Target ratio: {TARGET_RATIO}\n")
        report.write(f"Boundary threshold: {BOUNDARY_THRESHOLD}\n")
        report.write(f"Boundary weight: {BOUNDARY_WEIGHT}\n")
        report.write(
            f"Boundary samples/class: {BOUNDARY_SAMPLES_PER_CLASS:,}\n"
        )
        report.write(
            f"Maximum boundary reference: {MAX_BOUNDARY_REFERENCE:,}\n"
        )
        report.write(f"Synthetic neighbours: {SYNTH_NEIGHBORS}\n\n")

        report.write("Dataset size:\n")
        report.write(f"Original rows: {original_written:,}\n")
        report.write(f"Synthetic rows: {synthetic_written:,}\n")
        report.write(f"Final rows: {final_rows:,}\n")
        report.write(f"Original features: {len(feature_columns):,}\n")
        report.write(
            f"Constant features removed: {len(constant_columns):,}\n"
        )
        report.write(f"Final features: {len(usable_features):,}\n\n")

        report.write("Original class distribution:\n")
        report.write(class_distribution.to_string())

        report.write("\n\nACBS-SMOTE statistics:\n")
        report.write(statistics_df.to_string(index=False))

        report.write("\n\nOutput:\n")
        report.write(str(output_file))

        report.write(
            f"\n\nExecution time: {elapsed:.2f} seconds\n"
        )

    header("MODULE 03 COMPLETED")

    print(f"Training dataset       : {training_file.name}")
    print(f"Label column           : {label_column}")
    print(f"Original rows          : {original_written:,}")
    print(f"Synthetic rows         : {synthetic_written:,}")
    print(f"Final rows             : {final_rows:,}")
    print(f"Original features      : {len(feature_columns):,}")
    print(f"Constant features removed: {len(constant_columns):,}")
    print(f"Final features         : {len(usable_features):,}")

    print("\nBalanced dataset:")
    print(output_file)

    print("\nResults saved to:")
    print(STEP03_DIR)

    print(f"\nTotal execution time: {elapsed:.2f} seconds")

    print("\n" + "=" * 80)
    print("OPTIMIZED ACBS-SMOTE PROCESSING FINISHED")
    print("=" * 80)


if __name__ == "__main__":
    try:
        main()

    except KeyboardInterrupt:
        print("\nProcess interrupted by user.")
        sys.exit(1)

    except Exception as error:
        print("\n" + "=" * 80)
        print("MODULE 03 FAILED")
        print("=" * 80)
        print(f"\nError type    : {type(error).__name__}")
        print(f"Error message : {error}")
        print("\n" + "=" * 80)
        raise