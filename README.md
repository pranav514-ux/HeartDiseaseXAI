# HeartDiseaseXAI – HeartInsight

### Explainable Machine Learning-Based Heart Disease Prediction and Risk Assessment System

HeartInsight is a machine learning-based web application that predicts the possibility of heart disease using patient health information and provides explainable insights into model predictions.

## Features

- **Ensemble Prediction:** Combines four machine learning models:
  - Random Forest
  - Support Vector Machine (SVM)
  - Naive Bayes
  - XGBoost
- **Explainable AI:** Uses SHAP and Permutation Feature Importance (PFI) to explain model behavior.
- **Counterfactual Explanations:** Explores changes in input features associated with alternative model predictions.
- **Patient-Friendly Interface:** Provides understandable health-information inputs and prediction results.
- **Risk Assessment:** Displays prediction probabilities and individual model outputs.
- **Explainability Dashboard:** Presents model performance, feature importance and experimental results.

## Technology Stack

- Python
- Flask
- Scikit-learn
- XGBoost
- SHAP
- Pandas
- NumPy
- HTML, CSS and JavaScript

## Project Structure

```text
HeartDiseaseXAI/
├── app/
│   ├── app.py
│   ├── static/
│   └── templates/
├── data/
│   ├── raw/
│   └── processed/
├── docs/
├── models/
│   └── final_ensemble/
├── notebooks/
├── results/
├── src/
│   ├── data/
│   ├── models/
│   ├── prediction/
│   └── xai/
├── tests/
├── .gitignore
└── README.md
```

## Installation and Execution

1. Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd HeartDiseaseXAI
```

2. Create and activate a virtual environment:

```bash
python -m venv .venv
```

Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

3. Install dependencies:

```bash
pip install -r requirements_snapshot.txt
```

4. Run the Flask application:

```bash
python app/app.py
```

5. Open the application:

```text
http://127.0.0.1:5000
```

## Disclaimer

This project is an academic and research prototype developed for educational purposes. Its predictions are not medical diagnoses and should not be used as a substitute for professional medical advice.

## Project Status

Developed as a final-year undergraduate engineering project.
