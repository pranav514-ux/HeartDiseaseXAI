
from pathlib import Path

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.inspection import permutation_importance
from sklearn.metrics import f1_score, roc_auc_score


ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "processed" / "dataset1_clean.csv"
MODEL_DIR = ROOT / "models"
RESULT_DIR = ROOT / "results" / "xai"

RESULT_DIR.mkdir(parents=True, exist_ok=True)

# Patient-friendly display names.
# These labels affect graphs only, not model features.
DISPLAY_NAMES = {
    "age": "Age",
    "sex": "Sex",
    "cp": "Chest Pain Type",
    "trestbps": "Resting Blood Pressure",
    "chol": "Cholesterol",
    "fbs": "Fasting Blood Sugar",
    "restecg": "Resting ECG",
    "thalach": "Maximum Heart Rate",
    "exang": "Exercise-Induced Angina",
    "oldpeak": "ST Depression",
    "slope": "ST Segment Slope",
}

# Load the experiment dataset.
df = pd.read_csv(DATA_PATH)
X = df.drop(columns=["target"])
y = df["target"]

# Recreate the original 80:20 experiment split.
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y,
)

models = {
    "baseline": "dataset1_xgboost.json",
    "tuned": "dataset1_xgboost_tuned.json",
}

for name, filename in models.items():
    model_path = MODEL_DIR / filename

    if not model_path.exists():
        print(f"SKIPPED: Model not found: {model_path}")
        continue

    model = XGBClassifier()
    model.load_model(str(model_path))

    if model.n_features_in_ != X_test.shape[1]:
        print(f"SKIPPED: Feature-count mismatch for {name}")
        continue

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    print(f"\n=== XGBOOST {name.upper()} ===")
    print(f"Test F1: {f1_score(y_test, predictions):.4f}")
    print(f"Test ROC-AUC: {roc_auc_score(y_test, probabilities):.4f}")

    # Permutation Feature Importance.
    result = permutation_importance(
        model,
        X_test,
        y_test,
        scoring="f1",
        n_repeats=20,
        random_state=42,
        n_jobs=1,
    )

    importance_df = pd.DataFrame({
        "feature": X.columns,
        "f1_importance_mean": result.importances_mean,
        "f1_importance_std": result.importances_std,
    }).sort_values(
        "f1_importance_mean",
        ascending=False
    )

    # Save original feature names in CSV.
    csv_path = RESULT_DIR / f"dataset1_xgboost_{name}_pfi.csv"
    importance_df.to_csv(csv_path, index=False)

    # Use friendly labels only in the graph.
    plot_df = importance_df.sort_values(
        "f1_importance_mean"
    ).copy()

    plot_df["display_feature"] = (
        plot_df["feature"]
        .map(DISPLAY_NAMES)
        .fillna(plot_df["feature"])
    )

    fig, ax = plt.subplots(figsize=(10, 7))

    ax.barh(
        plot_df["display_feature"],
        plot_df["f1_importance_mean"],
        xerr=plot_df["f1_importance_std"],
        capsize=3,
    )

    ax.axvline(0, linewidth=0.8)

    ax.set_xlabel(
        "Decrease in test F1 after feature shuffling",
        fontsize=10
    )
    ax.set_ylabel("Patient Features", fontsize=10)
    ax.set_title(
        f"XGBoost {name.title()} — Permutation Feature Importance",
        fontsize=12,
        pad=12
    )

    ax.tick_params(axis="y", labelsize=9)
    ax.tick_params(axis="x", labelsize=9)

    fig.tight_layout()

    png_path = RESULT_DIR / f"dataset1_xgboost_{name}_pfi.png"
    fig.savefig(png_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    print("\nTop 5 features:")
    print(importance_df.head(5).to_string(index=False))
    print(f"CSV saved: {csv_path}")
    print(f"PNG saved: {png_path}")

print("\nXGBOOST PFI EXPERIMENT FINISHED")
