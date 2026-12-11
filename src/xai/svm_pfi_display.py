
from pathlib import Path

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[2]
RESULT_DIR = ROOT / "results" / "xai"

CSV_PATH = RESULT_DIR / "dataset1_svm_permutation_importance.csv"
PNG_PATH = RESULT_DIR / "dataset1_svm_permutation_importance.png"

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

if not CSV_PATH.exists():
    raise FileNotFoundError(f"SVM PFI CSV not found: {CSV_PATH}")

importance_df = pd.read_csv(CSV_PATH)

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
    capsize=3
)

ax.axvline(0, linewidth=0.8)
ax.set_xlabel("Mean decrease in F1 after shuffling")
ax.set_ylabel("Patient Features")
ax.set_title(
    "SVM — Permutation Feature Importance",
    fontsize=12,
    pad=12
)

ax.tick_params(axis="both", labelsize=9)

fig.tight_layout()
fig.savefig(PNG_PATH, dpi=200, bbox_inches="tight")
plt.close(fig)

print("SVM PFI graph successfully updated.")
print(f"Saved: {PNG_PATH}")
