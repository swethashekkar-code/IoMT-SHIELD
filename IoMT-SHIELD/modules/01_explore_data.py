
import hashlib
import warnings
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results" / "step01_data_exploration"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

CHUNK_SIZE = 100_000
CORRELATION_THRESHOLD = 0.95
TOP_CLASSES = 100

SUPPORTED_EXTENSIONS = {
    ".csv",
    ".txt",
    ".parquet",
    ".xlsx",
    ".xls"
}


def print_header(title):
    print()
    print("=" * 80)
    print(title)
    print("=" * 80)


def human_size(size_bytes):
    if size_bytes < 1024:
        return f"{size_bytes} B"

    if size_bytes < 1024 ** 2:
        return f"{size_bytes / 1024:.2f} KB"

    if size_bytes < 1024 ** 3:
        return f"{size_bytes / (1024 ** 2):.2f} MB"

    return f"{size_bytes / (1024 ** 3):.2f} GB"


def normalize_column_name(column_name):
    return (
        str(column_name)
        .strip()
        .lower()
        .replace(" ", "_")
        .replace("-", "_")
        .replace(".", "_")
    )


def detect_label_columns(columns):
    label_keywords = [
        "label",
        "class",
        "attack",
        "attack_type",
        "attacktype",
        "category",
        "target",
        "malicious",
        "benign",
        "traffic_type",
        "traffic_class",
        "type"
    ]

    candidates = []

    for column in columns:
        normalized = normalize_column_name(column)

        for keyword in label_keywords:
            if (
                normalized == keyword
                or normalized.endswith("_" + keyword)
                or normalized.startswith(keyword + "_")
            ):
                candidates.append(column)
                break

    return list(dict.fromkeys(candidates))


def is_probable_id_column(column_name):
    name = normalize_column_name(column_name)

    identifier_keywords = [
        "id",
        "flow_id",
        "flowid",
        "timestamp",
        "time",
        "date",
        "src_ip",
        "dst_ip",
        "source_ip",
        "destination_ip",
        "source",
        "destination",
        "ip"
    ]

    for keyword in identifier_keywords:
        if (
            name == keyword
            or name.startswith(keyword + "_")
            or name.endswith("_" + keyword)
        ):
            return True

    return False


def calculate_file_hash(file_path, chunk_size=1024 * 1024):
    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:
        while True:
            data = file.read(chunk_size)

            if not data:
                break

            sha256.update(data)

    return sha256.hexdigest()


def inspect_csv(file_path):
    print()
    print("-" * 80)
    print(f"Inspecting: {file_path.name}")
    print("-" * 80)

    try:
        header_df = pd.read_csv(
            file_path,
            nrows=0,
            low_memory=False
        )

        columns = list(header_df.columns)

    except Exception as error:
        print(f"ERROR reading header: {error}")
        return None

    label_columns = detect_label_columns(columns)

    row_count = 0
    duplicate_count = 0
    duplicate_hashes = set()

    missing_counts = Counter()
    non_missing_counts = Counter()

    numeric_sum = {}
    numeric_sum_sq = {}
    numeric_count = {}
    numeric_min = {}
    numeric_max = {}

    dtype_map = {}
    observed_unique_values = {}

    label_counts = {
        column: Counter()
        for column in label_columns
    }

    try:
        reader = pd.read_csv(
            file_path,
            chunksize=CHUNK_SIZE,
            low_memory=False
        )

        for chunk_number, chunk in enumerate(reader, start=1):
            print(
                f"  Chunk {chunk_number}: "
                f"{len(chunk):,} rows"
            )

            row_count += len(chunk)

            for column in chunk.columns:
                if column not in dtype_map:
                    dtype_map[column] = str(chunk[column].dtype)

            for column in chunk.columns:
                missing = int(chunk[column].isna().sum())
                non_missing = len(chunk) - missing

                missing_counts[column] += missing
                non_missing_counts[column] += non_missing

            numeric_columns = chunk.select_dtypes(
                include=np.number
            ).columns

            for column in numeric_columns:
                values = pd.to_numeric(
                    chunk[column],
                    errors="coerce"
                ).dropna()

                if len(values) == 0:
                    continue

                values = values.astype(float)

                if column not in numeric_sum:
                    numeric_sum[column] = 0.0
                    numeric_sum_sq[column] = 0.0
                    numeric_count[column] = 0
                    numeric_min[column] = np.inf
                    numeric_max[column] = -np.inf

                numeric_sum[column] += float(values.sum())
                numeric_sum_sq[column] += float(np.square(values).sum())
                numeric_count[column] += len(values)

                numeric_min[column] = min(
                    numeric_min[column],
                    float(values.min())
                )

                numeric_max[column] = max(
                    numeric_max[column],
                    float(values.max())
                )

            for label_column in label_columns:
                if label_column not in chunk.columns:
                    continue

                values = (
                    chunk[label_column]
                    .fillna("MISSING")
                    .astype(str)
                )

                counts = values.value_counts()

                label_counts[label_column].update(
                    counts.to_dict()
                )

            try:
                row_hashes = pd.util.hash_pandas_object(
                    chunk,
                    index=False
                )

                for row_hash in row_hashes:
                    hash_value = int(row_hash)

                    if hash_value in duplicate_hashes:
                        duplicate_count += 1
                    else:
                        duplicate_hashes.add(hash_value)

            except Exception as error:
                print("  Duplicate detection warning:", error)

            for column in chunk.columns:
                if column not in observed_unique_values:
                    observed_unique_values[column] = set()

                if len(observed_unique_values[column]) < 1000:
                    values = (
                        chunk[column]
                        .dropna()
                        .astype(str)
                        .unique()
                    )

                    remaining = (
                        1000
                        - len(observed_unique_values[column])
                    )

                    observed_unique_values[column].update(
                        values[:remaining]
                    )

    except Exception as error:
        print(f"ERROR processing CSV: {error}")
        return None

    dataset_summary = {
        "dataset": file_path.stem,
        "file_name": file_path.name,
        "file_path": str(file_path.relative_to(DATA_DIR)),
        "file_size_bytes": file_path.stat().st_size,
        "file_size": human_size(file_path.stat().st_size),
        "rows": row_count,
        "columns": len(columns),
        "duplicate_rows": duplicate_count,
        "candidate_label_columns": (
            ", ".join(map(str, label_columns))
            if label_columns
            else ""
        )
    }

    column_information = []

    for column in columns:
        missing = missing_counts.get(column, 0)
        non_missing = non_missing_counts.get(column, 0)

        column_information.append({
            "dataset": file_path.stem,
            "column": column,
            "dtype": dtype_map.get(column, "unknown"),
            "missing_count": missing,
            "non_missing_count": non_missing,
            "missing_percentage": (
                missing / row_count * 100
                if row_count > 0
                else 0
            ),
            "observed_unique_values": len(
                observed_unique_values.get(column, set())
            ),
            "probable_identifier": is_probable_id_column(column),
            "candidate_label": column in label_columns
        })

    missing_information = []

    for column in columns:
        missing = missing_counts.get(column, 0)

        missing_information.append({
            "dataset": file_path.stem,
            "column": column,
            "missing_count": missing,
            "total_rows": row_count,
            "missing_percentage": (
                missing / row_count * 100
                if row_count > 0
                else 0
            )
        })

    numeric_statistics = []

    for column in numeric_sum:
        count = numeric_count[column]

        mean = (
            numeric_sum[column] / count
            if count > 0
            else np.nan
        )

        variance = (
            numeric_sum_sq[column] / count - mean ** 2
            if count > 0
            else np.nan
        )

        variance = max(variance, 0)
        std = np.sqrt(variance)

        numeric_statistics.append({
            "dataset": file_path.stem,
            "column": column,
            "count": count,
            "mean": mean,
            "std": std,
            "min": numeric_min[column],
            "max": numeric_max[column]
        })

    label_information = []

    for label_column, counts in label_counts.items():
        sorted_counts = sorted(
            counts.items(),
            key=lambda x: x[1],
            reverse=True
        )

        for rank, (class_value, count) in enumerate(
            sorted_counts[:TOP_CLASSES],
            start=1
        ):
            percentage = (
                count / row_count * 100
                if row_count > 0
                else 0
            )

            label_information.append({
                "dataset": file_path.stem,
                "label_column": label_column,
                "class_value": class_value,
                "count": count,
                "percentage": percentage,
                "rank": rank
            })

    return {
        "dataset_summary": dataset_summary,
        "column_information": column_information,
        "missing_information": missing_information,
        "numeric_statistics": numeric_statistics,
        "label_information": label_information,
        "columns": columns,
        "label_columns": label_columns
    }


print_header("STEP 01 - IoMT-SHIELD DATA EXPLORATION")

print(f"Project root : {PROJECT_ROOT}")
print(f"Data folder  : {DATA_DIR}")
print(f"Output folder: {RESULTS_DIR}")

if not DATA_DIR.exists():
    raise FileNotFoundError(
        "\nDataset folder was not found.\n\n"
        f"Expected location:\n{DATA_DIR}\n\n"
        "Place the actual CICIoMT2024 files inside "
        "the data folder."
    )


print_header("STEP 02 - FILE DISCOVERY")

all_files = [
    path
    for path in DATA_DIR.rglob("*")
    if path.is_file()
]

print(f"Total files discovered: {len(all_files):,}")

if len(all_files) == 0:
    raise FileNotFoundError(
        "\nNo files were found inside:\n"
        f"{DATA_DIR}"
    )

for path in all_files:
    print(f"  {path.relative_to(DATA_DIR)}")


print_header("STEP 03 - FILE INVENTORY")

file_inventory = []

for file_path in all_files:
    try:
        size_bytes = file_path.stat().st_size
    except OSError:
        size_bytes = 0

    extension = file_path.suffix.lower()

    file_inventory.append({
        "file_name": file_path.name,
        "relative_path": str(file_path.relative_to(DATA_DIR)),
        "extension": extension,
        "size_bytes": size_bytes,
        "size": human_size(size_bytes),
        "supported": extension in SUPPORTED_EXTENSIONS
    })

file_inventory_df = pd.DataFrame(file_inventory)

file_inventory_df.to_csv(
    RESULTS_DIR / "01_file_inventory.csv",
    index=False
)

print("Saved: 01_file_inventory.csv")


print_header("STEP 04 - FILE TYPE SUMMARY")

file_type_summary = (
    file_inventory_df
    .groupby("extension", dropna=False)
    .agg(
        file_count=("file_name", "count"),
        total_size_bytes=("size_bytes", "sum")
    )
    .reset_index()
)

file_type_summary["total_size"] = (
    file_type_summary["total_size_bytes"].apply(human_size)
)

file_type_summary.to_csv(
    RESULTS_DIR / "02_file_type_summary.csv",
    index=False
)

print(file_type_summary.to_string(index=False))


csv_files = [
    path
    for path in all_files
    if path.suffix.lower() == ".csv"
]

print()
print(
    f"CSV files available for inspection: "
    f"{len(csv_files):,}"
)


print_header("STEP 05 - DEEP DATASET INSPECTION")

dataset_summaries = []
all_column_information = []
all_missing_information = []
all_numeric_statistics = []
all_label_information = []

inspection_results = {}

for file_path in csv_files:
    result = inspect_csv(file_path)

    if result is None:
        continue

    inspection_results[file_path.name] = result

    dataset_summaries.append(result["dataset_summary"])
    all_column_information.extend(result["column_information"])
    all_missing_information.extend(result["missing_information"])
    all_numeric_statistics.extend(result["numeric_statistics"])
    all_label_information.extend(result["label_information"])


print_header("STEP 06 - SAVING DATASET ANALYSIS")

pd.DataFrame(dataset_summaries).to_csv(
    RESULTS_DIR / "03_dataset_summary.csv",
    index=False
)

pd.DataFrame(all_column_information).to_csv(
    RESULTS_DIR / "04_column_information.csv",
    index=False
)

pd.DataFrame(all_missing_information).to_csv(
    RESULTS_DIR / "05_missing_value_analysis.csv",
    index=False
)

pd.DataFrame(all_numeric_statistics).to_csv(
    RESULTS_DIR / "06_numeric_statistics.csv",
    index=False
)

pd.DataFrame(all_label_information).to_csv(
    RESULTS_DIR / "07_class_distribution.csv",
    index=False
)

print("Dataset analysis files saved.")


print_header("STEP 07 - LABEL ANALYSIS")

if all_label_information:
    label_df = pd.DataFrame(all_label_information)
    print(label_df.to_string(index=False))
else:
    print("No candidate label column detected.")


print_header("STEP 08 - GLOBAL CLASS DISTRIBUTION")

if all_label_information:
    label_df = pd.DataFrame(all_label_information)

    global_distribution = (
        label_df
        .groupby(
            ["label_column", "class_value"],
            as_index=False
        )["count"]
        .sum()
    )

    global_distribution["percentage"] = (
        global_distribution
        .groupby("label_column")["count"]
        .transform(lambda x: x / x.sum() * 100)
    )

    global_distribution.to_csv(
        RESULTS_DIR / "08_global_label_distribution.csv",
        index=False
    )

    print(
        global_distribution
        .sort_values(
            ["label_column", "count"],
            ascending=[True, False]
        )
        .to_string(index=False)
    )

else:
    print("Global class distribution unavailable.")


print_header("STEP 09 - NONZERO MISSING VALUES")

if all_missing_information:
    missing_df = pd.DataFrame(all_missing_information)

    nonzero_missing = (
        missing_df[missing_df["missing_count"] > 0]
        .sort_values("missing_percentage", ascending=False)
    )

else:
    nonzero_missing = pd.DataFrame()

nonzero_missing.to_csv(
    RESULTS_DIR / "09_nonzero_missing_values.csv",
    index=False
)

print(
    f"Columns containing missing values: "
    f"{len(nonzero_missing):,}"
)

if len(nonzero_missing) > 0:
    print(nonzero_missing.head(50).to_string(index=False))


print_header("STEP 10 - CONSTANT FEATURE ANALYSIS")

constant_records = []

for file_name, result in inspection_results.items():
    for column_info in result["column_information"]:
        if column_info["observed_unique_values"] <= 1:
            constant_records.append({
                "dataset": column_info["dataset"],
                "column": column_info["column"],
                "observed_unique_values": column_info[
                    "observed_unique_values"
                ]
            })

constant_df = pd.DataFrame(constant_records)

constant_df.to_csv(
    RESULTS_DIR / "10_constant_features.csv",
    index=False
)

print(f"Constant columns detected: {len(constant_df):,}")

if len(constant_df) > 0:
    print(constant_df.to_string(index=False))


print_header("STEP 11 - CORRELATION ANALYSIS")

correlation_summary = []

for file_path in csv_files:
    print()
    print(f"Analyzing: {file_path.name}")

    try:
        sample_df = pd.read_csv(
            file_path,
            nrows=CHUNK_SIZE,
            low_memory=False
        )

    except Exception as error:
        print(f"Could not read file: {error}")
        continue

    numeric_df = sample_df.select_dtypes(include=np.number)

    if numeric_df.shape[1] < 2:
        print("Insufficient numeric features.")
        continue

    correlation_matrix = numeric_df.corr(method="pearson")
    stem = file_path.stem

    correlation_matrix.to_csv(
        RESULTS_DIR / f"correlation_{stem}.csv"
    )

    high_correlation_pairs = []
    columns = list(correlation_matrix.columns)

    for i in range(len(columns)):
        for j in range(i + 1, len(columns)):
            value = correlation_matrix.iloc[i, j]

            if pd.isna(value):
                continue

            if abs(value) >= CORRELATION_THRESHOLD:
                high_correlation_pairs.append({
                    "dataset": stem,
                    "feature_1": columns[i],
                    "feature_2": columns[j],
                    "correlation": value,
                    "absolute_correlation": abs(value)
                })

    high_corr_df = pd.DataFrame(high_correlation_pairs)

    high_corr_df.to_csv(
        RESULTS_DIR / f"high_correlation_{stem}.csv",
        index=False
    )

    correlation_summary.append({
        "dataset": stem,
        "numeric_features": numeric_df.shape[1],
        "high_correlation_pairs": len(high_correlation_pairs),
        "threshold": CORRELATION_THRESHOLD,
        "sample_rows_used": len(sample_df)
    })

    print(f"Numeric features: {numeric_df.shape[1]:,}")
    print(f"High-correlation pairs: {len(high_correlation_pairs):,}")


pd.DataFrame(correlation_summary).to_csv(
    RESULTS_DIR / "correlation_summary.csv",
    index=False
)


print_header("STEP 12 - DATA TYPE SUMMARY")

if all_column_information:
    dtype_df = pd.DataFrame([
        {
            "dataset": item["dataset"],
            "column": item["column"],
            "dtype": item["dtype"]
        }
        for item in all_column_information
    ])

    dtype_summary = (
        dtype_df
        .groupby(["dataset", "dtype"], as_index=False)
        .size()
        .rename(columns={"size": "column_count"})
    )

else:
    dtype_summary = pd.DataFrame()

dtype_summary.to_csv(
    RESULTS_DIR / "11_dtype_summary.csv",
    index=False
)

print(dtype_summary.to_string(index=False))


print_header("STEP 13 - IDENTIFIER-LIKE FEATURES")

identifier_records = []

for item in all_column_information:
    if item["probable_identifier"]:
        identifier_records.append({
            "dataset": item["dataset"],
            "column": item["column"],
            "dtype": item["dtype"],
            "reason": "Identifier/time/network-address keyword"
        })

identifier_df = pd.DataFrame(identifier_records)

identifier_df.to_csv(
    RESULTS_DIR / "12_identifier_candidates.csv",
    index=False
)

print(f"Identifier-like candidates: {len(identifier_df):,}")

if len(identifier_df) > 0:
    print(identifier_df.to_string(index=False))


print_header("STEP 14 - FILE HASHING")

hash_records = []

for file_path in all_files:
    try:
        file_hash = calculate_file_hash(file_path)
    except Exception as error:
        file_hash = f"ERROR: {error}"

    hash_records.append({
        "file_name": file_path.name,
        "relative_path": str(file_path.relative_to(DATA_DIR)),
        "sha256": file_hash
    })

pd.DataFrame(hash_records).to_csv(
    RESULTS_DIR / "13_file_hashes.csv",
    index=False
)

print("SHA-256 hashes generated.")


print_header("STEP 15 - FINAL EXPLORATION REPORT")

report = []

report.append("IoMT-SHIELD - MODULE 01 DATA EXPLORATION REPORT")
report.append("=" * 80)
report.append("")
report.append(f"Project root: {PROJECT_ROOT}")
report.append(f"Data folder: {DATA_DIR}")
report.append(f"Total files discovered: {len(all_files):,}")
report.append(f"CSV files inspected: {len(csv_files):,}")
report.append("")

report.append("DATASET SUMMARY")
report.append("-" * 80)

for summary in dataset_summaries:
    report.append(f"Dataset: {summary['dataset']}")
    report.append(f"File: {summary['file_name']}")
    report.append(f"Rows: {summary['rows']:,}")
    report.append(f"Columns: {summary['columns']:,}")
    report.append(f"File size: {summary['file_size']}")
    report.append(
        f"Duplicate rows: {summary['duplicate_rows']:,}"
    )
    report.append(
        f"Candidate labels: {summary['candidate_label_columns']}"
    )
    report.append("")

report.append("MISSING VALUE SUMMARY")
report.append("-" * 80)
report.append(
    f"Columns with missing values: {len(nonzero_missing):,}"
)

if len(nonzero_missing) > 0:
    for _, row in nonzero_missing.head(50).iterrows():
        report.append(
            f"{row['dataset']} | "
            f"{row['column']} | "
            f"{int(row['missing_count']):,} | "
            f"{row['missing_percentage']:.4f}%"
        )

report.append("")
report.append("CONSTANT FEATURE SUMMARY")
report.append("-" * 80)
report.append(f"Constant columns: {len(constant_df):,}")
report.append("")

report.append("IDENTIFIER-LIKE FEATURES")
report.append("-" * 80)
report.append(f"Identifier candidates: {len(identifier_df):,}")
report.append("")

report.append("CORRELATION SUMMARY")
report.append("-" * 80)

for item in correlation_summary:
    report.append(
        f"{item['dataset']} | "
        f"numeric features={item['numeric_features']} | "
        f"high correlation pairs={item['high_correlation_pairs']} | "
        f"threshold={item['threshold']} | "
        f"sample rows={item['sample_rows_used']}"
    )

report.append("")
report.append("LABEL SUMMARY")
report.append("-" * 80)

if all_label_information:
    for item in all_label_information:
        report.append(
            f"{item['dataset']} | "
            f"{item['label_column']} | "
            f"{item['class_value']} | "
            f"{item['count']:,} | "
            f"{item['percentage']:.4f}%"
        )
else:
    report.append("No candidate label columns detected.")

report.append("")
report.append("GENERATED OUTPUT FILES")
report.append("-" * 80)

for output_file in sorted(RESULTS_DIR.iterdir()):
    if output_file.is_file():
        report.append(output_file.name)

report_path = RESULTS_DIR / "14_data_exploration_report.txt"

with open(report_path, "w", encoding="utf-8") as file:
    file.write("\n".join(report))


print_header("MODULE 01 COMPLETED")

print(f"Files discovered       : {len(all_files):,}")
print(f"CSV files inspected    : {len(csv_files):,}")
print(f"Datasets successfully  : {len(dataset_summaries):,}")
print(f"Label records          : {len(all_label_information):,}")
print(f"Missing-value columns  : {len(nonzero_missing):,}")
print(f"Constant columns       : {len(constant_df):,}")
print(f"Identifier candidates  : {len(identifier_df):,}")

print()
print("Results saved to:")
print(RESULTS_DIR)

print()
print("Module 01 finished successfully.")
print("=" * 80)
