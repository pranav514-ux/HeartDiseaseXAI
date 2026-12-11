from pathlib import Path
import json
import numpy as np
import pandas as pd
import xgboost as xgb
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "processed" / "dataset1_clean.csv"
MODELS = ROOT / "models"
OUT = ROOT / "results" / "xai"
OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA)
X = df.drop(columns=["target"])
y = df["target"].astype(int)

_, X_test, _, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

model_files = {
    "baseline": MODELS / "dataset1_xgboost.json",
    "tuned": MODELS / "dataset1_xgboost_tuned.json",
}

def predict(model, row):
    return int(model.predict(row)[0])

all_results = []

for name, path in model_files.items():
    if not path.exists():
        print(f"Skipping {name}: model file not found: {path}")
        continue

    model = xgb.XGBClassifier()
    model.load_model(str(path))

    records = []
    checked = 0

    # Examine up to 30 held-out records.
    for idx in X_test.index[:30]:
        original = X.loc[[idx]].copy()
        original_class = predict(model, original)
        original_prob = float(model.predict_proba(original)[0, 1])
        found = False

        # Try values actually observed in the dataset.
        for feature in X.columns:
            candidates = X[feature].dropna().unique()
            candidates = sorted(candidates, key=lambda v: abs(float(v) - float(original.iloc[0][feature])))

            for value in candidates:
                if value == original.iloc[0][feature]:
                    continue

                changed = original.copy()
                changed.loc[:, feature] = value

                if predict(model, changed) != original_class:
                    records.append({
                        "sample_index": int(idx),
                        "original_prediction": original_class,
                        "original_probability_class_1": original_prob,
                        "changed_feature": feature,
                        "original_value": original.iloc[0][feature],
                        "counterfactual_value": value,
                        "counterfactual_prediction": predict(model, changed),
                        "counterfactual_probability_class_1":
                            float(model.predict_proba(changed)[0, 1]),
                        "features_changed": 1,
                    })
                    found = True
                    break

            if found:
                break

        checked += 1
        if not found:
            records.append({
                "sample_index": int(idx),
                "original_prediction": original_class,
                "original_probability_class_1": original_prob,
                "changed_feature": "No single-feature flip found",
                "original_value": "",
                "counterfactual_value": "",
                "counterfactual_prediction": original_class,
                "counterfactual_probability_class_1": original_prob,
                "features_changed": 0,
            })

    result = pd.DataFrame(records)
    csv_path = OUT / f"dataset1_xgboost_{name}_counterfactuals.csv"
    result.to_csv(csv_path, index=False)

    successful = result["features_changed"].sum()
    print(f"\n{name.upper()} XGBOOST COUNTERFACTUALS")
    print(f"Samples checked: {checked}")
    print(f"Single-feature flips found: {successful}")
    print(f"Results saved: {csv_path}")
    print(result.head(5).to_string(index=False))

    all_results.append({
        "model": name,
        "samples_checked": checked,
        "single_feature_flips": int(successful),
        "success_rate": float(successful / checked) if checked else 0,
    })

if all_results:
    summary = pd.DataFrame(all_results)
    summary_path = OUT / "dataset1_xgboost_counterfactual_summary.csv"
    summary.to_csv(summary_path, index=False)

    ax = summary.plot(
        x="model", y="success_rate", kind="bar",
        legend=False, ylim=(0, 1), rot=0,
        title="XGBoost Counterfactual Flip Rate"
    )
    ax.set_ylabel("Fraction of samples")
    ax.set_xlabel("Model")
    plt.tight_layout()
    png_path = OUT / "dataset1_xgboost_counterfactual_success_rate.png"
    plt.savefig(png_path, dpi=160)
    plt.close()

    print(f"\nSummary saved: {summary_path}")
    print(f"Graph saved: {png_path}")
