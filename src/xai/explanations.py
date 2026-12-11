
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = PROJECT_ROOT / "results" / "xai"
REPORT_DIR = PROJECT_ROOT / "results" / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

RESULT_FILES = {
    "dataset1_svm_pfi": "dataset1_svm_permutation_importance.csv",
    "dataset1_extra_trees_pfi": "dataset1_deduplicated_extra_trees_pfi.csv",
    "dataset1_svm_counterfactuals": "dataset1_counterfactual_multi_sample.csv",
    "dataset1_extra_trees_counterfactuals": (
        "dataset1_deduplicated_extra_trees_counterfactuals.csv"
    ),
    "dataset2_lr_pfi": "dataset2_lr13_permutation_importance.csv",
    "dataset2_counterfactuals": "dataset2_counterfactual_multi_sample.csv",
}


def load_explainability_results():
    records = []

    for result_name, filename in RESULT_FILES.items():
        path = RESULTS_DIR / filename

        if not path.is_file():
            records.append({
                "result_name": result_name,
                "rows": 0,
                "columns": 0,
                "status": "Missing file",
            })
            continue

        try:
            df = pd.read_csv(path)
            records.append({
                "result_name": result_name,
                "rows": len(df),
                "columns": len(df.columns),
                "status": "Loaded",
            })
        except Exception as exc:
            records.append({
                "result_name": result_name,
                "rows": 0,
                "columns": 0,
                "status": f"Error: {exc}",
            })

    return pd.DataFrame(records)


def get_top_features(filename, top_n=5):
    path = RESULTS_DIR / filename

    if not path.is_file():
        raise FileNotFoundError(f"Importance file not found: {path}")

    df = pd.read_csv(path)

    importance_columns = [
        col for col in df.columns
        if "importance" in col.lower()
        and "mean" in col.lower()
    ]

    if not importance_columns:
        raise ValueError(
            f"No mean importance column found. "
            f"Available columns: {list(df.columns)}"
        )

    importance_column = (
        "f1_importance_mean"
        if "f1_importance_mean" in importance_columns
        else importance_columns[0]
    )

    if "feature" not in df.columns:
        raise ValueError("The importance file has no 'feature' column.")

    return (
        df[["feature", importance_column]]
        .sort_values(importance_column, ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )


if __name__ == "__main__":
    summary = load_explainability_results()
    output_file = REPORT_DIR / "explainability_summary.csv"
    summary.to_csv(output_file, index=False)

    print("EXPLAINABILITY RESULTS SUMMARY")
    print(f"Result files checked: {len(summary)}")
    print(f"Loaded: {(summary['status'] == 'Loaded').sum()}")
    print(f"Missing or failed: {(summary['status'] != 'Loaded').sum()}")
    print(f"Summary saved to: {output_file}")
    print(summary.to_string(index=False))

    print("\nTOP 5 FEATURES — DATASET 1 SVM")
    try:
        print(
            get_top_features(
                "dataset1_svm_permutation_importance.csv"
            ).to_string(index=False)
        )
    except (ValueError, FileNotFoundError) as exc:
        print(f"Could not display top features: {exc}")
