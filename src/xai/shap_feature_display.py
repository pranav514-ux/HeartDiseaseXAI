from pathlib import Path
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[2]

SHAP_DIR = ROOT / "results" / "xai" / "shap"

CSV_PATH = SHAP_DIR / "shap_importance.csv"
PNG_PATH = SHAP_DIR / "shap_feature_importance.png"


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


importance_df = pd.read_csv(CSV_PATH)

plot_df = importance_df.sort_values(
    "mean_absolute_shap"
).copy()

plot_df["display_feature"] = (
    plot_df["feature"]
    .map(DISPLAY_NAMES)
    .fillna(plot_df["feature"])
)

fig, ax = plt.subplots(figsize=(10, 7))

ax.barh(
    plot_df["display_feature"],
    plot_df["mean_absolute_shap"]
)

ax.set_xlabel("Mean Absolute SHAP Value")
ax.set_ylabel("Patient Features")

ax.set_title(
    "SHAP Feature Importance",
    fontsize=13,
    pad=12
)

ax.tick_params(axis="both", labelsize=9)

fig.tight_layout()

fig.savefig(
    PNG_PATH,
    dpi=200,
    bbox_inches="tight"
)

plt.close(fig)

print("SHAP Feature Importance graph successfully updated.")
print(f"Saved: {PNG_PATH}")