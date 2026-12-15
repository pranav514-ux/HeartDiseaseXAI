
from pathlib import Path

import numpy as np
import joblib
import pandas as pd
import xgboost as xgb

from sklearn.preprocessing import MinMaxScaler

from flask import (
    Flask, render_template, request, send_from_directory,
    redirect, url_for, session
)


app = Flask(__name__)
app.secret_key = "heartinsight-local-development-key"


# =========================================================
# PROJECT PATHS AND FEATURES
# =========================================================

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models" / "final_ensemble"
XAI_DIR = ROOT / "results" / "xai"
DATA_PATH = ROOT / "data" / "processed" / "dataset1_clean.csv"

FEATURES = [
    "age", "sex", "cp", "trestbps", "chol", "fbs",
    "restecg", "thalach", "exang", "oldpeak", "slope"
]


# =========================================================
# LOAD TRAINED MODELS
# =========================================================

random_forest = joblib.load(MODEL_DIR / "random_forest.pkl")
svm = joblib.load(MODEL_DIR / "svm.pkl")
naive_bayes = joblib.load(MODEL_DIR / "naive_bayes.pkl")

xgboost_model = xgb.XGBClassifier()
xgboost_model.load_model(str(MODEL_DIR / "xgboost_tuned.json"))

MODELS = {
    "Random Forest": random_forest,
    "SVM": svm,
    "XGBoost": xgboost_model,
    "Naive Bayes": naive_bayes
}


# =========================================================
# PATIENT-SPECIFIC SHAP EXPLAINER
# =========================================================

background_data = pd.read_csv(DATA_PATH)[FEATURES]

SHAP_BACKGROUND = background_data.sample(
    n=min(40, len(background_data)),
    random_state=42
)


def ensemble_probability_for_shap(data):
    data_df = pd.DataFrame(data, columns=FEATURES)

    model_probabilities = []

    for model in MODELS.values():
        probabilities = model.predict_proba(data_df)[:, 1]
        model_probabilities.append(probabilities)

    return np.mean(model_probabilities, axis=0)


try:
    import shap

    SHAP_EXPLAINER = shap.PermutationExplainer(
        ensemble_probability_for_shap,
        SHAP_BACKGROUND,
        feature_names=FEATURES,
        seed=42
    )
except ImportError:
    SHAP_EXPLAINER = None


# =========================================================
# LOAD EXPERIMENT RESULTS
# =========================================================

def load_table(filename, top_n=None, importance=False):

    path = XAI_DIR / filename

    if not path.is_file():
        return None

    try:
        df = pd.read_csv(path)

        if importance and "feature" in df.columns:

            columns = [
                col for col in df.columns
                if "importance" in col.lower()
                and "mean" in col.lower()
            ]

            if columns:
                df = df.sort_values(
                    columns[0],
                    ascending=False
                )

        if top_n:
            df = df.head(top_n)

        df = df.fillna("")

        return {
            "columns": list(df.columns),
            "rows": df.astype(str).to_dict(orient="records")
        }

    except Exception as exc:

        return {
            "columns": ["Error"],
            "rows": [{"Error": str(exc)}]
        }


# =========================================================
# COUNTERFACTUAL GENERATION
# =========================================================

def generate_counterfactual(input_df, original_prediction):

    try:

        data = pd.read_csv(DATA_PATH)

        X = data[FEATURES].copy()
        y = data["target"].astype(int)

        candidates = X[y != original_prediction].copy()

        if candidates.empty:
            return None

        scaler = MinMaxScaler()
        scaler.fit(X)

        original_scaled = scaler.transform(input_df)
        candidates_scaled = scaler.transform(candidates)

        distances = np.sqrt(
            np.sum(
                (candidates_scaled - original_scaled) ** 2,
                axis=1
            )
        )

        nearest_indices = np.argsort(distances)[:30]

        for index in nearest_indices:

            candidate = candidates.iloc[[index]].copy()

            candidate_probabilities = [
                model.predict_proba(candidate)[0][1]
                for model in MODELS.values()
            ]

            new_probability = float(
                np.mean(candidate_probabilities)
            )

            new_prediction = int(new_probability >= 0.5)

            if new_prediction != original_prediction:

                changes = []

                for feature in FEATURES:

                    old_value = float(input_df.iloc[0][feature])
                    new_value = float(candidate.iloc[0][feature])

                    if old_value != new_value:

                        changes.append({
                            "feature": feature,
                            "old_value": old_value,
                            "new_value": new_value
                        })

                return {
                    "changes": changes,
                    "new_prediction": new_prediction,
                    "new_probability": round(
                        new_probability * 100, 2
                    )
                }

        return None

    except Exception as exc:

        print("Counterfactual error:", exc)
        return None


# =========================================================
# HOME PAGE
# =========================================================

@app.route("/")
def home():

    return render_template("home.html")


# =========================================================
# PATIENT INPUT AND PREDICTION
# =========================================================

@app.route("/predict", methods=["GET", "POST"])
def predict():

    error = None

    if request.method == "POST":

        try:

            patient_data = {
                "age": float(request.form["age"]),
                "sex": int(request.form["sex"]),
                "cp": int(request.form["cp"]),
                "trestbps": float(request.form["trestbps"]),
                "chol": float(request.form["chol"]),
                "fbs": int(request.form["fbs"]),
                "restecg": int(request.form["restecg"]),
                "thalach": float(request.form["thalach"]),
                "exang": int(request.form["exang"]),
                "oldpeak": float(request.form["oldpeak"]),
                "slope": int(request.form["slope"])
            }

            input_df = pd.DataFrame(
                [patient_data],
                columns=FEATURES
            )

            individual_results = {}
            probabilities = []

            # Individual model predictions
            for name, model in MODELS.items():

                probability = float(
                    model.predict_proba(input_df)[0][1]
                )

                prediction = int(
                    model.predict(input_df)[0]
                )

                individual_results[name] = {
                    "prediction": prediction,
                    "probability": round(
                        probability * 100, 2
                    )
                }

                probabilities.append(probability)

            # Four-model soft voting
            ensemble_probability = (
                sum(probabilities) / len(probabilities)
            )

            ensemble_prediction = int(
                ensemble_probability >= 0.5
            )

            # Counterfactual explanation
            counterfactual = generate_counterfactual(
                input_df,
                ensemble_prediction
            )

            # Patient-specific ensemble SHAP when SHAP is available
            if SHAP_EXPLAINER is not None:
                shap_explanation = SHAP_EXPLAINER(
                    input_df,
                    max_evals=69
                )

                shap_values = np.array(
                    shap_explanation.values
                ).reshape(-1)

                base_value = float(
                    np.array(
                        shap_explanation.base_values
                    ).reshape(-1)[0]
                )
            else:
                base_value = float(
                    ensemble_probability_for_shap(SHAP_BACKGROUND)
                    .mean()
                )
                baseline = input_df.copy()
                shap_values = []

                for feature in FEATURES:
                    perturbed = baseline.copy()
                    perturbed[feature] = SHAP_BACKGROUND[feature].mean()
                    perturbed_probability = float(
                        ensemble_probability_for_shap(perturbed)[0]
                    )
                    shap_values.append(
                        perturbed_probability - ensemble_probability
                    )

            shap_features = []

            for feature, value in zip(FEATURES, shap_values):

                contribution = float(value) * 100

                shap_features.append({

                    "feature": feature,

                    "contribution": round(
                        contribution, 2
                    ),

                    "direction": (
                        "Increases predicted probability"
                        if contribution > 0
                        else "Decreases predicted probability"
                    ),

                    "width": 0
                })

            max_contribution = max(
                [
                    abs(item["contribution"])
                    for item in shap_features
                ] + [0.01]
            )

            for item in shap_features:

                item["width"] = (
                    abs(item["contribution"])
                    / max_contribution
                ) * 100

            shap_features.sort(
                key=lambda item: abs(item["contribution"]),
                reverse=True
            )

            result = {

                "prediction": ensemble_prediction,

                "probability": round(
                    ensemble_probability * 100, 2
                ),

                "models": individual_results,

                "patient": patient_data,

                "shap_features": shap_features,

                "shap_base": round(
                    base_value * 100, 2
                ),

                "counterfactual": counterfactual
            }

            session["prediction_result"] = result

            return redirect(url_for("prediction"))

        except (ValueError, KeyError) as exc:

            error = f"Invalid or missing input: {exc}"

        except Exception as exc:

            import traceback
            traceback.print_exc()
            error = f"Prediction error: {exc}"

    return render_template(
        "index.html",
        error=error
    )


# =========================================================
# PATIENT-SPECIFIC PREDICTION RESULTS
# =========================================================

@app.route("/prediction")
def prediction():

    result = session.get("prediction_result")

    if not result:
        return redirect(url_for("predict"))

    return render_template(
        "prediction.html",
        result=result
    )


# =========================================================
# PATIENT-SPECIFIC RISK ASSESSMENT
# =========================================================

@app.route("/risk-assessment")
def risk_assessment():

    result = session.get("prediction_result")

    if not result:
        return redirect(url_for("predict"))

    # Feature names and patient-friendly descriptions
    feature_details = {

        "age": {
            "name": "Age",
            "explanation": (
                "This represents the patient's age in years. "
                "The model uses age as one of the characteristics "
                "when calculating its prediction."
            )
        },

        "sex": {
            "name": "Sex",
            "explanation": (
                "This records the patient's sex as entered in the "
                "form. The model uses this category when calculating "
                "its prediction."
            )
        },

        "cp": {
            "name": "Chest Pain Type",
            "explanation": (
                "This represents the chest pain category selected "
                "for the patient. Different categories can influence "
                "the model's estimated probability differently."
            )
        },

        "trestbps": {
            "name": "Resting Blood Pressure",
            "explanation": (
                "This is the patient's recorded resting blood "
                "pressure, measured in mm Hg. The model considers "
                "this measurement when making its prediction."
            )
        },

        "chol": {
            "name": "Cholesterol",
            "explanation": (
                "This is the recorded serum cholesterol value in "
                "mg/dl. The model uses this measurement as one of "
                "its prediction inputs."
            )
        },

        "fbs": {
            "name": "Fasting Blood Sugar",
            "explanation": (
                "This records whether the fasting blood sugar "
                "category was marked Yes or No. The selected "
                "category contributed to the model's prediction."
            )
        },

        "restecg": {
            "name": "Resting ECG",
            "explanation": (
                "This represents the resting electrocardiogram "
                "category selected for the patient. The model "
                "considers this recorded category."
            )
        },

        "thalach": {
            "name": "Maximum Heart Rate",
            "explanation": (
                "This is the maximum heart rate recorded for the "
                "patient during the test, measured in beats per "
                "minute. The model uses this measurement."
            )
        },

        "exang": {
            "name": "Exercise-Induced Angina",
            "explanation": (
                "This records whether exercise-induced angina was "
                "reported as Yes or No. The selected response "
                "influenced the model's estimated probability."
            )
        },

        "oldpeak": {
            "name": "ST Depression",
            "explanation": (
                "This is the recorded ST depression value. The "
                "model considers this measurement when calculating "
                "its prediction."
            )
        },

        "slope": {
            "name": "ST Segment Slope",
            "explanation": (
                "This represents the ST segment slope category "
                "selected for the patient. The model learned "
                "relationships between this category and its "
                "prediction target."
            )
        }
    }

    patient = result["patient"]

    # Convert encoded values into understandable labels
    patient_values = {

        "age": f'{patient["age"]} years',

        "sex": (
            "Male" if patient["sex"] == 1 else "Female"
        ),

        "cp": {
            1: "Typical Angina",
            2: "Atypical Angina",
            3: "Non-Anginal Pain",
            4: "Asymptomatic"
        }.get(
            patient["cp"],
            str(patient["cp"])
        ),

        "trestbps": f'{patient["trestbps"]} mm Hg',

        "chol": f'{patient["chol"]} mg/dl',

        "fbs": (
            "Yes" if patient["fbs"] == 1 else "No"
        ),

        "restecg": {
            0: "Normal",
            1: "ST-T Wave Abnormality",
            2: "Left Ventricular Hypertrophy"
        }.get(
            patient["restecg"],
            str(patient["restecg"])
        ),

        "thalach": f'{patient["thalach"]} bpm',

        "exang": (
            "Yes" if patient["exang"] == 1 else "No"
        ),

        "oldpeak": str(patient["oldpeak"]),

        "slope": {
            0: "Upsloping",
            1: "Flat",
            2: "Downsloping",
            3: "Other / Unclassified"
        }.get(
            patient["slope"],
            str(patient["slope"])
        )
    }

    increasing_factors = []
    decreasing_factors = []

    # Prepare patient-specific SHAP explanations
    for item in result["shap_features"]:

        factor = dict(item)

        details = feature_details.get(
            item["feature"],
            {
                "name": item["feature"],
                "explanation": (
                    "This feature contributed to the model's "
                    "estimated probability."
                )
            }
        )

        # IMPORTANT:
        # The HTML template uses feature_name.
        factor["feature_name"] = details["name"]

        # Keep display_name available as well.
        factor["display_name"] = details["name"]

        factor["patient_value"] = patient_values.get(
            item["feature"],
            "Not available"
        )

        factor["explanation"] = details["explanation"]

        factor["width"] = round(
            float(item["width"]),
            2
        )

        if item["contribution"] > 0:

            increasing_factors.append(factor)

        elif item["contribution"] < 0:

            decreasing_factors.append(factor)

    # Count individual model class predictions
    higher_count = sum(
        1
        for model in result["models"].values()
        if model["prediction"] == 1
    )

    lower_count = (
        len(result["models"]) - higher_count
    )

    # Model agreement description
    if higher_count == len(result["models"]):

        model_agreement = (
            "All models predict the positive class"
        )

    elif lower_count == len(result["models"]):

        model_agreement = (
            "All models predict the negative class"
        )

    elif higher_count > lower_count:

        model_agreement = (
            "Most models predict the positive class"
        )

    elif lower_count > higher_count:

        model_agreement = (
            "Most models predict the negative class"
        )

    else:

        model_agreement = (
            "The models are evenly divided"
        )

    # Overall model assessment
    assessment = (
        "Higher Risk Indicated"
        if result["prediction"] == 1
        else "Lower Risk Indicated"
    )

    # Patient-friendly summary
    summary = (
        f"The ensemble model estimates a "
        f"{result['probability']}% probability of the positive class. "
        f"This is {'at or above' if result['prediction'] == 1 else 'below'} "
        f"the 50% classification threshold. "
        f"{higher_count} of the {len(result['models'])} individual models "
        f"predict the positive class, while {lower_count} "
        f"predict the negative class."
    )

    return render_template(

        "risk_assessment.html",

        result=result,

        assessment=assessment,

        increasing_factors=increasing_factors,

        decreasing_factors=decreasing_factors,

        higher_count=higher_count,

        lower_count=lower_count,

        model_agreement=model_agreement,

        summary=summary
    )


# =========================================================
# GENERAL EXPERIMENT EXPLAINABILITY DASHBOARD
# =========================================================

@app.route("/explainability")
def explainability():

    pfi_results = [

        {
            "title": "SVM — Permutation Feature Importance",
            "model": "SVM",
            "dataset": "Dataset 1",
            "table": load_table(
                "dataset1_svm_permutation_importance.csv",
                top_n=8,
                importance=True
            )
        },

        {
            "title": "Tuned XGBoost — Permutation Feature Importance",
            "model": "Tuned XGBoost",
            "dataset": "Dataset 1",
            "table": load_table(
                "dataset1_xgboost_tuned_pfi.csv",
                top_n=8,
                importance=True
            )
        },

        {
            "title": "Extra Trees — Permutation Feature Importance",
            "model": "Extra Trees",
            "dataset": "Deduplicated Dataset 1",
            "table": load_table(
                "dataset1_deduplicated_extra_trees_pfi.csv",
                top_n=8,
                importance=True
            )
        }
    ]

    shap_table = load_table(
        "shap/shap_importance.csv",
        top_n=10
    )

    counterfactual_results = [

        {
            "title": "SVM Counterfactual Evaluation",
            "model": "SVM",
            "table": load_table(
                "dataset1_counterfactual_evaluation_summary.csv"
            )
        },

        {
            "title": "Extra Trees Counterfactual Evaluation",
            "model": "Extra Trees",
            "table": load_table(
                "dataset1_deduplicated_extra_trees_counterfactual_summary.csv"
            )
        }
    ]

    image_files = [

        {
            "title": "SVM — Permutation Feature Importance",
            "file": "dataset1_svm_permutation_importance.png",
            "model": "SVM"
        },

        {
            "title": "Tuned XGBoost — Permutation Feature Importance",
            "file": "dataset1_xgboost_tuned_pfi.png",
            "model": "Tuned XGBoost"
        },

        {
            "title": "Extra Trees — Permutation Feature Importance",
            "file": "dataset1_deduplicated_extra_trees_pfi.png",
            "model": "Extra Trees"
        },

        {
            "title": "SHAP Feature Importance",
            "file": "shap/shap_feature_importance.png",
            "model": "Tuned XGBoost"
        },

        {
            "title": "SHAP Summary Plot",
            "file": "shap/shap_summary.png",
            "model": "Tuned XGBoost"
        },


        {
            "title": "Counterfactual Evaluation",
            "file": "dataset1_counterfactual_success_rate.png",
            "model": "Experiment evaluation"
        },

        {
            "title": "XGBoost Counterfactual Evaluation",
            "file": "dataset1_xgboost_counterfactual_success_rate.png",
            "model": "XGBoost"
        }
    ]

    available_images = [

        item for item in image_files

        if (XAI_DIR / item["file"]).is_file()
    ]

    return render_template(

        "explainability.html",

        pfi_results=pfi_results,

        shap_table=shap_table,

        counterfactual_results=counterfactual_results,

        images=available_images
    )


# =========================================================
# SERVE EXPLAINABILITY IMAGES
# =========================================================

@app.route("/xai-image/<path:filename>")
def xai_image(filename):

    return send_from_directory(
        XAI_DIR,
        filename
    )


# =========================================================
# RUN FLASK APPLICATION
# =========================================================

if __name__ == "__main__":

    app.run(debug=True)
