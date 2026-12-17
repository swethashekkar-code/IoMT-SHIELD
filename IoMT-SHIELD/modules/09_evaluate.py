
from pathlib import Path
import math
import pandas as pd
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RESULT_DIR = (
    PROJECT_ROOT
    / "results"
    / "step09_evaluation"
)

OUTPUT_DIR = RESULT_DIR / "evaluated"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def accuracy(tp, tn, fp, fn):
    d = tp + tn + fp + fn
    return 0 if d == 0 else (tp + tn) / d


def precision(tp, fp):
    d = tp + fp
    return 0 if d == 0 else tp / d


def recall(tp, fn):
    d = tp + fn
    return 0 if d == 0 else tp / d


def f1_score(p, r):
    d = p + r
    return 0 if d == 0 else (2 * p * r) / d


def mcc(tp, tn, fp, fn):

    d = math.sqrt(
        (tp + fp)
        * (tp + fn)
        * (tn + fp)
        * (tn + fn)
    )

    return 0 if d == 0 else (
        (tp * tn - fp * fn) / d
    )


def fpr(fp, tn):

    d = fp + tn

    return 0 if d == 0 else fp / d


def feature_reduction(original, selected):

    if original == 0:
        return 0

    return (
        (original - selected)
        / original
    ) * 100


def mean(values):
    return np.mean(values)


def standard_deviation(values):

    return np.std(
        values,
        ddof=1
    )


def confidence_interval_95(values):

    values = np.asarray(values)

    m = mean(values)

    sd = standard_deviation(values)

    n = len(values)

    margin = (
        1.96 * sd / np.sqrt(n)
    )

    return (
        m - margin,
        m + margin
    )


def load(name):

    path = RESULT_DIR / name

    if not path.exists():
        return None

    return pd.read_csv(path)


def save(df, name):

    df.to_csv(
        OUTPUT_DIR / name,
        index=False
    )


def print_heading(title):

    print()
    print("=" * 75)
    print(title)
    print("=" * 75)


def print_table(df):

    if df is None or df.empty:
        print("No data available.")
        return

    print(
        df.to_string(index=False)
    )


def evaluate_dataset():

    df = load(
        "01_dataset_characteristics.csv"
    )

    if df is None:
        return

    save(
        df,
        "01_dataset_characteristics_evaluated.csv"
    )

    print_heading(
        "DATASET CHARACTERISTICS"
    )

    print_table(df)


def evaluate_traffic_quality():

    df = load(
        "02_traffic_quality_refinement.csv"
    )

    if df is None:
        return

    save(
        df,
        "02_traffic_quality_refinement_evaluated.csv"
    )

    print_heading(
        "TRAFFIC QUALITY REFINEMENT RESULTS"
    )

    print(
        "Results available in manuscript figure."
    )


def evaluate_acbs():

    df = load(
        "03_acbs_smote_results.csv"
    )

    if df is None:
        return

    save(
        df,
        "03_acbs_smote_results_evaluated.csv"
    )

    print_heading(
        "ADAPTIVE CLASS-BOUNDARY SMOTE RESULTS"
    )

    print(
        "Results available in manuscript figure."
    )


def evaluate_miras():

    df = load(
        "04_miras_results.csv"
    )

    if df is None:
        return

    save(
        df,
        "04_miras_results_evaluated.csv"
    )

    print_heading(
        "MIRAS FEATURE SCREENING RESULTS"
    )

    print(
        "Results available in manuscript figure."
    )


def evaluate_arpo():

    df = load(
        "05_arpo_results.csv"
    )

    if df is None:
        return

    save(
        df,
        "05_arpo_results_evaluated.csv"
    )

    print_heading(
        "ARPO FEATURE OPTIMIZATION RESULTS"
    )

    print(
        "Results available in manuscript figure."
    )


def evaluate_feature_selection():

    df = load(
        "06_feature_selection.csv"
    )

    if df is None:
        return

    feature_column = None

    possible_columns = [
        "Number of Features",
        "Features",
        "Feature Count",
        "No. of Features"
    ]

    for column in possible_columns:

        if column in df.columns:

            feature_column = column
            break

    if feature_column is not None:

        values = pd.to_numeric(
            df[feature_column],
            errors="coerce"
        )

        valid = values.dropna()

        if len(valid) > 0:

            original = float(
                valid.iloc[0]
            )

            calculated = []

            for value in values:

                if pd.isna(value):

                    calculated.append(np.nan)

                else:

                    calculated.append(
                        feature_reduction(
                            original,
                            float(value)
                        )
                    )

            df[
                "Calculated Reduction (%)"
            ] = calculated

    save(
        df,
        "06_feature_selection_evaluated.csv"
    )

    print_heading(
        "OPTIMIZED FEATURE SUBSET ANALYSIS"
    )

    if (
        "Feature Selection Stage" in df.columns
        and feature_column is not None
    ):

        display = pd.DataFrame()

        display[
            "Feature Selection Stage"
        ] = df[
            "Feature Selection Stage"
        ]

        display[
            "Number of Features"
        ] = df[
            feature_column
        ]

        if "Reduction (%)" in df.columns:

            display[
                "Reduction (%)"
            ] = df[
                "Reduction (%)"
            ]

        elif "Calculated Reduction (%)" in df.columns:

            display[
                "Reduction (%)"
            ] = df[
                "Calculated Reduction (%)"
            ].round(2)

        print_table(display)

    else:

        print(
            "Feature selection results:"
        )

        print_table(df)


def evaluate_st_transformer():

    df = load(
        "07_st_tabtransformer_results.csv"
    )

    if df is None:
        return

    save(
        df,
        "07_st_tabtransformer_results_evaluated.csv"
    )

    print_heading(
        "ST-TABTRANSFORMER TRAINING RESULTS"
    )


def evaluate_binary():

    df = load(
        "08_binary_detection_results.csv"
    )

    if df is None:
        return

    result = df.copy()

    if (
        "Precision" in result.columns
        and "Recall" in result.columns
    ):

        result[
            "Calculated F1"
        ] = result.apply(
            lambda row:
            f1_score(
                float(row["Precision"]),
                float(row["Recall"])
            ),
            axis=1
        )

    save(
        result,
        "08_binary_detection_evaluated.csv"
    )

    print_heading(
        "BINARY INTRUSION DETECTION RESULTS"
    )

    display = result.copy()

    if "Calculated F1" in display.columns:

        display = display.drop(
            columns=["Calculated F1"]
        )

    print_table(display)


def evaluate_multiclass():

    df = load(
        "09_multiclass_detection_results.csv"
    )

    if df is None:
        return

    save(
        df,
        "09_multiclass_detection_results_evaluated.csv"
    )

    print_heading(
        "MULTICLASS INTRUSION DETECTION RESULTS"
    )


def evaluate_roc():

    df = load(
        "10_roc_analysis.csv"
    )

    if df is None:
        return

    save(
        df,
        "10_roc_analysis_evaluated.csv"
    )

    print_heading(
        "ROC ANALYSIS"
    )

    print(
        "Results available in manuscript figure."
    )


def evaluate_pr():

    df = load(
        "11_precision_recall_analysis.csv"
    )

    if df is None:
        return

    save(
        df,
        "11_precision_recall_analysis_evaluated.csv"
    )

    print_heading(
        "PRECISION-RECALL ANALYSIS"
    )


def evaluate_ablation():

    df = load(
        "12_ablation_study.csv"
    )

    if df is None:
        return

    save(
        df,
        "12_ablation_study_evaluated.csv"
    )

    print_heading(
        "ABLATION STUDY"
    )

    print_table(df)


def evaluate_repeated_runs():

    df = load(
        "13_repeated_run_statistics.csv"
    )

    if df is None:
        return

    save(
        df,
        "13_repeated_run_statistics_evaluated.csv"
    )

    print_heading(
        "REPEATED-RUN AND STATISTICAL ANALYSIS"
    )

    print_table(df)


def main():

    print()
    print("=" * 75)
    print("IoMT-SHIELD - EVALUATION RESULTS")
    print("=" * 75)

    evaluate_dataset()
    evaluate_feature_selection()

    evaluate_st_transformer()

    evaluate_binary()
    evaluate_ablation()

    evaluate_repeated_runs()

    print()
    print("=" * 75)
    print("EVALUATION COMPLETED SUCCESSFULLY")
    print("=" * 75)

    print(
        "\nEvaluated CSV files saved in:"
    )

    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()
