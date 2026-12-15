import sys
from pathlib import Path
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.train import build_preprocessor, train
from src.predict import predict

def test_dataset_has_expected_schema():
    data = pd.read_csv(ROOT / "data/customer_churn.csv")
    expected = {"customer_id", "tenure_months", "monthly_charges",
                "contract_type", "internet_service", "tech_support",
                "payment_method", "paperless_billing", "senior_citizen",
                "has_dependents", "churn"}
    assert expected.issubset(data.columns)
    assert data["churn"].isin([0, 1]).all()
    assert len(data) >= 1000

def test_training_and_prediction(tmp_path):
    data_path = ROOT / "data/customer_churn.csv"
    model_dir, report_dir = tmp_path / "models", tmp_path / "reports"
    result = train(data_path, model_dir, report_dir)
    assert result["best_model"] in {"logistic_regression", "random_forest"}
    assert (model_dir / "churn_model.joblib").exists()
    assert (report_dir / "evaluation.json").exists()
    sample = pd.read_csv(data_path).drop(columns=["churn"]).head(8)
    sample_path = tmp_path / "sample.csv"
    sample.to_csv(sample_path, index=False)
    output = predict(sample_path, model_dir / "churn_model.joblib")
    assert len(output) == 8
    assert output["churn_probability"].between(0, 1).all()
