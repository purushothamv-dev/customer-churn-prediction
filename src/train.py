"""Train and compare churn-classification models."""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, classification_report,
                             confusion_matrix)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
TARGET = "churn"
DROP_COLUMNS = ["customer_id", TARGET]

def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric = X.select_dtypes(include=["number"]).columns.tolist()
    categorical = X.select_dtypes(exclude=["number"]).columns.tolist()
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("numeric", numeric_pipe, numeric),
        ("categorical", categorical_pipe, categorical),
    ])

def train(data_path: Path, model_dir: Path, report_dir: Path) -> dict:
    data = pd.read_csv(data_path)
    if TARGET not in data:
        raise ValueError(f"Dataset must contain target column '{TARGET}'.")
    if data[TARGET].nunique() != 2:
        raise ValueError("Target column must contain exactly two classes.")

    X = data.drop(columns=[c for c in DROP_COLUMNS if c in data.columns])
    y = data[TARGET].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    candidates = {
        "logistic_regression": LogisticRegression(max_iter=1500, class_weight="balanced"),
        "random_forest": RandomForestClassifier(
            n_estimators=350, max_depth=12, min_samples_leaf=3,
            class_weight="balanced", random_state=42, n_jobs=-1
        ),
    }
    results = {}
    fitted = {}
    for name, estimator in candidates.items():
        pipeline = Pipeline([
            ("preprocessor", build_preprocessor(X_train)),
            ("classifier", estimator),
        ])
        pipeline.fit(X_train, y_train)
        pred = pipeline.predict(X_test)
        scores = pipeline.predict_proba(X_test)[:, 1]
        results[name] = {
            "accuracy": float(accuracy_score(y_test, pred)),
            "precision": float(precision_score(y_test, pred, zero_division=0)),
            "recall": float(recall_score(y_test, pred, zero_division=0)),
            "f1": float(f1_score(y_test, pred, zero_division=0)),
            "roc_auc": float(roc_auc_score(y_test, scores)),
        }
        fitted[name] = pipeline

    best_name = max(results, key=lambda name: results[name]["roc_auc"])
    best_model = fitted[best_name]
    best_pred = best_model.predict(X_test)
    model_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, model_dir / "churn_model.joblib")

    summary = {
        "best_model": best_name,
        "models": results,
        "test_rows": int(len(X_test)),
        "train_rows": int(len(X_train)),
        "classification_report": classification_report(
            y_test, best_pred, output_dict=True, zero_division=0
        ),
        "confusion_matrix": confusion_matrix(y_test, best_pred).tolist(),
        "features": X.columns.tolist(),
    }
    (report_dir / "evaluation.json").write_text(json.dumps(summary, indent=2))
    return summary

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train customer churn models.")
    parser.add_argument("--data", type=Path, default=ROOT / "data/customer_churn.csv")
    parser.add_argument("--model-dir", type=Path, default=ROOT / "models")
    parser.add_argument("--report-dir", type=Path, default=ROOT / "reports")
    args = parser.parse_args()
    result = train(args.data, args.model_dir, args.report_dir)
    print(json.dumps({
        "best_model": result["best_model"],
        "metrics": result["models"][result["best_model"]],
        "reports_saved_to": str(args.report_dir),
    }, indent=2))
