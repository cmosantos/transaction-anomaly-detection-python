"""
Detect anomalies in financial transactions using Python and Isolation Forest.

The project uses a synthetic dataset and focuses on portfolio learning:
- data loading
- preprocessing
- anomaly detection
- result export
- basic business interpretation
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "sample_transactions.csv"
OUTPUT_PATH = PROJECT_ROOT / "data" / "transactions_with_anomalies.csv"


NUMERIC_FEATURES = ["amount", "hour", "is_international"]
CATEGORICAL_FEATURES = ["merchant_category", "country"]


def load_transactions(path: Path = DATA_PATH) -> pd.DataFrame:
    """Load transactions from a CSV file."""
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Run src/generate_sample_data.py first."
        )

    return pd.read_csv(path)


def build_model() -> Pipeline:
    """Build a preprocessing and anomaly detection pipeline."""
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), NUMERIC_FEATURES),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )

    model = IsolationForest(
        n_estimators=200,
        contamination=0.04,
        random_state=42,
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model),
        ]
    )


def apply_business_rules(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add simple rule-based signals to make the output easier to understand.

    These rules do not replace the ML model. They help explain why a transaction
    deserves attention from a support, fraud, or operations perspective.
    """
    df = df.copy()

    df["high_amount_flag"] = df["amount"] >= 1500
    df["night_transaction_flag"] = df["hour"].between(0, 5)
    df["foreign_transaction_flag"] = df["is_international"] == 1

    df["risk_reason"] = "Regular pattern"

    df.loc[df["high_amount_flag"], "risk_reason"] = "High transaction amount"
    df.loc[df["night_transaction_flag"], "risk_reason"] = "Unusual transaction time"
    df.loc[df["foreign_transaction_flag"], "risk_reason"] = "International transaction"

    df.loc[
        df["high_amount_flag"] & df["night_transaction_flag"] & df["foreign_transaction_flag"],
        "risk_reason",
    ] = "High amount, night time and international transaction"

    return df


def detect_anomalies(df: pd.DataFrame) -> pd.DataFrame:
    """Train the model and return transactions with anomaly labels."""
    required_columns = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    missing_columns = [column for column in required_columns if column not in df.columns]

    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    pipeline = build_model()
    predictions = pipeline.fit_predict(df[required_columns])
    scores = pipeline.named_steps["model"].decision_function(
        pipeline.named_steps["preprocessor"].transform(df[required_columns])
    )

    result = df.copy()
    result["anomaly_score"] = scores
    result["is_anomaly"] = predictions == -1
    result["status"] = result["is_anomaly"].map({True: "Review", False: "Approved"})

    return apply_business_rules(result)


def summarize_results(df: pd.DataFrame) -> None:
    """Print a simple summary for terminal execution."""
    total_transactions = len(df)
    total_anomalies = int(df["is_anomaly"].sum())
    anomaly_rate = (total_anomalies / total_transactions) * 100

    print("\nTransaction Anomaly Detection Summary")
    print("-" * 45)
    print(f"Total transactions: {total_transactions}")
    print(f"Transactions flagged for review: {total_anomalies}")
    print(f"Anomaly rate: {anomaly_rate:.2f}%")
    print(f"Output file: {OUTPUT_PATH}")

    print("\nTop suspicious transactions:")
    columns_to_show = [
        "transaction_id",
        "user_id",
        "amount",
        "merchant_category",
        "country",
        "hour",
        "status",
        "risk_reason",
    ]
    print(
        df.sort_values("anomaly_score")
        .head(10)[columns_to_show]
        .to_string(index=False)
    )


def main() -> None:
    df = load_transactions()
    result = detect_anomalies(df)
    result.to_csv(OUTPUT_PATH, index=False)
    summarize_results(result)


if __name__ == "__main__":
    main()
