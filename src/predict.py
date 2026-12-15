"""Make churn predictions using the trained pipeline."""
import argparse
from pathlib import Path
import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

def predict(input_path: Path, model_path: Path) -> pd.DataFrame:
    model = joblib.load(model_path)
    customers = pd.read_csv(input_path)
    ids = customers["customer_id"] if "customer_id" in customers else pd.Series(
        [f"ROW_{i+1}" for i in range(len(customers))]
    )
    features = customers.drop(columns=["customer_id"], errors="ignore")
    probabilities = model.predict_proba(features)[:, 1]
    labels = model.predict(features)
    return pd.DataFrame({
        "customer_id": ids,
        "churn_prediction": labels.astype(int),
        "churn_probability": probabilities.round(4),
        "risk_segment": pd.cut(
            probabilities, bins=[-0.001, 0.35, 0.65, 1.001],
            labels=["Low", "Medium", "High"]
        ).astype(str),
    })

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict customer churn.")
    parser.add_argument("--input", type=Path, required=True, help="CSV of customer features")
    parser.add_argument("--model", type=Path, default=ROOT / "models/churn_model.joblib")
    parser.add_argument("--output", type=Path, default=ROOT / "reports/predictions.csv")
    args = parser.parse_args()
    result = predict(args.input, args.model)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)
    print(f"Saved {len(result)} predictions to {args.output}")
