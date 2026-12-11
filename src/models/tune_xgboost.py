
from pathlib import Path
import json

import pandas as pd
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score
)

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "processed" / "dataset1_clean.csv"
MODEL_DIR = ROOT / "models"
RESULT_DIR = ROOT / "results" / "tables"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

# Load processed Dataset 1
df = pd.read_csv(DATA_PATH)
X = df.drop(columns=["target"])
y = df["target"].astype(int)

# Keep the same split sizes as the recorded baseline.
# Use stratification so class proportions are maintained.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# Search a manageable set of XGBoost hyperparameters.
base_model = XGBClassifier(
    objective="binary:logistic",
    eval_metric="logloss",
    tree_method="hist",
    random_state=42,
    n_jobs=1
)

param_grid = {
    "n_estimators": [100, 200],
    "max_depth": [3, 5],
    "learning_rate": [0.03, 0.1],
    "subsample": [0.8],
    "colsample_bytree": [0.8],
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

search = GridSearchCV(
    estimator=base_model,
    param_grid=param_grid,
    scoring="f1",
    cv=cv,
    n_jobs=1,
    refit=True,
    verbose=1
)

print("Starting XGBoost hyperparameter tuning...")
search.fit(X_train, y_train)

best_model = search.best_estimator_
y_pred = best_model.predict(X_test)
y_prob = best_model.predict_proba(X_test)[:, 1]

metrics = {
    "Experiment": "Dataset 1 - 11 features",
    "Model": "XGBoost Tuned",
    "Train rows": len(X_train),
    "Test rows": len(X_test),
    "Accuracy": accuracy_score(y_test, y_pred),
    "Precision": precision_score(y_test, y_pred, zero_division=0),
    "Recall": recall_score(y_test, y_pred, zero_division=0),
    "F1": f1_score(y_test, y_pred, zero_division=0),
    "ROC-AUC": roc_auc_score(y_test, y_prob),
    "Best CV F1": search.best_score_,
}

# Save the tuned model separately; preserve the original baseline model.
best_model.save_model(str(MODEL_DIR / "dataset1_xgboost_tuned.json"))

pd.DataFrame([metrics]).to_csv(
    RESULT_DIR / "xgboost_tuned_results.csv", index=False
)

with open(RESULT_DIR / "xgboost_tuned_params.json", "w", encoding="utf-8") as f:
    json.dump(search.best_params_, f, indent=2)

print("\nXGBOOST TUNING RESULTS")
print("Best parameters:", search.best_params_)
print(f"Best cross-validation F1: {search.best_score_:.4f}")
for key, value in metrics.items():
    if isinstance(value, float):
        print(f"{key}: {value:.4f}")
    else:
        print(f"{key}: {value}")

print("\nSaved tuned model and results.")
