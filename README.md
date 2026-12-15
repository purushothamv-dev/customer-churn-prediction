# Customer Churn Prediction System (Project 009)

A machine-learning classification project that estimates whether a customer is likely to leave a subscription-based service. It compares Logistic Regression and Random Forest using a reproducible preprocessing and evaluation pipeline.

> **Dataset note:** `data/customer_churn.csv` is a fully synthetic dataset created for learning and portfolio demonstration. It does not contain real customer information and should not be used to make real business decisions.

## Project highlights

- 2,500 synthetic customer records.
- Mixed numerical and categorical features.
- Missing-value-ready preprocessing with `SimpleImputer`.
- Categorical encoding with `OneHotEncoder`.
- Standardized numeric features.
- Logistic Regression and Random Forest comparison.
- Stratified train/test split.
- Accuracy, precision, recall, F1-score, ROC-AUC, confusion matrix.
- Saved model pipeline and batch prediction CLI.
- Automated tests with `pytest`.

## Repository structure

```text
009-customer-churn-prediction-ml/
├── data/
│   └── customer_churn.csv
├── models/                 # generated model is ignored by Git
├── reports/                # generated evaluation files are ignored
├── src/
│   ├── __init__.py
│   ├── train.py
│   └── predict.py
├── tests/
│   └── test_project.py
├── .gitignore
├── requirements.txt
└── README.md
```

## Setup

Python 3.10+ is recommended.

```bash
python -m venv .venv
```

Windows PowerShell:
```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

macOS/Linux:
```bash
source .venv/bin/activate
pip install -r requirements.txt
```

## Train and compare models

Run from the project root:

```bash
python -m src.train
```

The script trains both candidate models, selects the one with the higher ROC-AUC on the held-out test set, then writes:

- `models/churn_model.joblib`
- `reports/evaluation.json`

The evaluation JSON includes both models' metrics, the selected model, classification report, confusion matrix, and feature list.

## Predict new customers

Create a CSV with the same feature columns as the training data. `customer_id` is optional; the target column `churn` must not be included.

```bash
python -m src.predict --input data/new_customers.csv --output reports/predictions.csv
```

Optional model path:
```bash
python -m src.predict --input data/new_customers.csv --model models/churn_model.joblib --output reports/predictions.csv
```

Output columns:
- `customer_id`
- `churn_prediction` (0 = likely to stay, 1 = predicted churn)
- `churn_probability`
- `risk_segment` (Low / Medium / High; illustrative thresholds)

## Run tests

```bash
pytest -q
```

## Features used

| Feature | Meaning |
|---|---|
| tenure_months | Customer relationship length |
| monthly_charges | Monthly subscription charge |
| contract_type | Month-to-month, one-year, or two-year |
| internet_service | Fiber optic, DSL, or none |
| tech_support | Whether support is subscribed |
| payment_method | Payment channel |
| paperless_billing | Paperless billing preference |
| senior_citizen | Synthetic binary indicator |
| has_dependents | Whether customer has dependents |

## Modeling decisions

- **Stratification** preserves the churn class ratio across train and test partitions.
- **ROC-AUC** is used to select the model because it evaluates ranking across probability thresholds.
- **Class weighting** helps reduce the effect of class imbalance.
- **Pipelines** ensure preprocessing is fitted only on training data and applied consistently at inference time.

## Important limitations

This is an educational demonstration using synthetic data. Metrics on synthetic data do not establish real-world performance. Before production use, obtain appropriately governed real data, assess data quality and fairness, calibrate thresholds against business costs, validate on time-separated data, and monitor model drift.

## Suggested GitHub description

Machine learning project that predicts customer churn using Logistic Regression and Random Forest, with end-to-end preprocessing, model evaluation, batch predictions, and automated tests.

## Suggested topics

`machine-learning` `python` `scikit-learn` `classification` `customer-churn` `random-forest` `logistic-regression` `data-science`
