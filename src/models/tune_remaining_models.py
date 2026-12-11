
from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score
)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"
OUT_DIR = ROOT / "results" / "tables"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

def build_model(name):
    if name == "Logistic Regression":
        estimator = LogisticRegression(max_iter=3000)
        grid = {"model__C": [0.01, 0.1, 1, 10]}
    elif name == "Decision Tree":
        estimator = DecisionTreeClassifier(random_state=RANDOM_STATE)
        grid = {
            "model__max_depth": [3, 5, 8, None],
            "model__min_samples_leaf": [1, 3, 5],
            "model__criterion": ["gini", "entropy"],
        }
    elif name == "KNN":
        estimator = KNeighborsClassifier()
        grid = {
            "model__n_neighbors": [3, 5, 7, 9, 11],
            "model__weights": ["uniform", "distance"],
        }
    elif name == "Naive Bayes":
        estimator = GaussianNB()
        grid = {"model__var_smoothing": np.logspace(-11, -7, 5)}
    elif name == "SVM":
        estimator = SVC(probability=True, random_state=RANDOM_STATE)
        grid = [
            {"model__kernel": ["linear"], "model__C": [0.1, 1, 10]},
            {"model__kernel": ["rbf"], "model__C": [0.1, 1, 10],
             "model__gamma": ["scale", "auto"]},
        ]
    else:
        raise ValueError(f"Unsupported model: {name}")

    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", estimator),
    ])
    return pipeline, grid


experiments = [
    ("dataset1_clean.csv", "Dataset 1 - 11 features",
     ["Logistic Regression", "Decision Tree", "KNN", "Naive Bayes"],
     None),
    ("dataset2_clean.csv", "Dataset 2 - 13 features",
     ["Decision Tree", "SVM", "Naive Bayes"],
     None),
]

# Dataset 1 contains 11 features; Dataset 2 contains 13.
all_rows = []

for filename, label, model_names, _ in experiments:
    df = pd.read_csv(DATA_DIR / filename)
    X = df.drop(columns=["target"])
    y = df["target"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE,
        stratify=y
    )

    for name in model_names:
        print(f"\nTuning {name} — {label} ...")
        pipeline, grid = build_model(name)

        search = GridSearchCV(
            pipeline,
            grid,
            scoring="f1",
            cv=5,
            n_jobs=1,
            refit=True,
            error_score="raise",
        )
        search.fit(X_train, y_train)

        model = search.best_estimator_
        pred = model.predict(X_test)
        prob = model.predict_proba(X_test)[:, 1]

        row = {
            "Dataset": label,
            "Model": name,
            "Best CV F1": search.best_score_,
            "Test Accuracy": accuracy_score(y_test, pred),
            "Test Precision": precision_score(y_test, pred, zero_division=0),
            "Test Recall": recall_score(y_test, pred, zero_division=0),
            "Test F1": f1_score(y_test, pred, zero_division=0),
            "Test ROC-AUC": roc_auc_score(y_test, prob),
            "Best parameters": json.dumps(search.best_params_, default=str),
        }
        all_rows.append(row)

        safe_name = (
            label.lower().replace(" ", "_").replace("-", "")
            + "_" + name.lower().replace(" ", "_")
        )
        model_path = MODEL_DIR / f"{safe_name}_tuned.joblib"

        import joblib
        joblib.dump(model, model_path)

        print("Best parameters:", search.best_params_)
        print(f"Best CV F1: {search.best_score_:.4f}")
        print(f"Test F1: {row['Test F1']:.4f}")
        print(f"Test accuracy: {row['Test Accuracy']:.4f}")
        print("Saved model:", model_path)

output = OUT_DIR / "remaining_tuned_model_results.csv"
pd.DataFrame(all_rows).to_csv(output, index=False)

print("\nREMAINING TUNING EXPERIMENTS COMPLETE")
print("Experiments completed:", len(all_rows))
print("Results saved:", output)
print(pd.DataFrame(all_rows).to_string(index=False))
