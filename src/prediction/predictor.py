
from pathlib import Path

import joblib
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = PROJECT_ROOT / "models" / "dataset1_tuned_svm_pipeline.joblib"
DATASET_PATH = PROJECT_ROOT / "data" / "processed" / "dataset1_clean.csv"


def load_model():
    """Load the saved Dataset 1 prediction pipeline."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    return joblib.load(MODEL_PATH)


def predict_heart_disease(input_data):
    """Predict class and probability for one patient's feature values."""
    model = load_model()

    if isinstance(input_data, dict):
        input_data = pd.DataFrame([input_data])
    elif not isinstance(input_data, pd.DataFrame):
        raise TypeError("Input must be a dictionary or pandas DataFrame.")

    if input_data.shape[0] != 1:
        raise ValueError("Provide exactly one patient record.")

    prediction = int(model.predict(input_data)[0])

    result = {
        "prediction": prediction,
        "interpretation": (
            "Heart disease predicted"
            if prediction == 1
            else "Heart disease not predicted"
        ),
    }

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(input_data)[0]
        result["probability_class_1"] = float(
            probabilities[list(model.classes_).index(1)]
        )

    return result


if __name__ == "__main__":
    dataset = pd.read_csv(DATASET_PATH)
    X = dataset.drop(columns=["target"])

    sample = X.iloc[[0]]
    print("Testing saved model with one dataset record...")
    print(predict_heart_disease(sample))
