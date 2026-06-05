"""
Generate a synthetic transaction dataset for anomaly detection experiments.

This script creates normal and suspicious transactions to make the project
reproducible without using real financial data.
"""

from __future__ import annotations

import random
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd


OUTPUT_PATH = Path(__file__).resolve().parents[1] / "data" / "sample_transactions.csv"


MERCHANT_CATEGORIES = [
    "grocery",
    "restaurant",
    "transport",
    "online_shopping",
    "pharmacy",
    "subscription",
    "electronics",
]

COUNTRIES = ["BR", "US", "PT", "ES", "DE"]


def create_normal_transaction(transaction_id: int, user_id: int) -> dict:
    """Create a transaction that follows a common spending pattern."""
    base_date = datetime(2026, 1, 1)
    transaction_date = base_date + timedelta(days=random.randint(0, 90))

    category = random.choice(MERCHANT_CATEGORIES[:-1])
    amount_by_category = {
        "grocery": (20, 180),
        "restaurant": (25, 220),
        "transport": (5, 80),
        "online_shopping": (40, 350),
        "pharmacy": (15, 160),
        "subscription": (20, 120),
    }

    minimum, maximum = amount_by_category[category]

    return {
        "transaction_id": f"TX-{transaction_id:05d}",
        "user_id": f"USER-{user_id:03d}",
        "amount": round(random.uniform(minimum, maximum), 2),
        "merchant_category": category,
        "country": "BR" if random.random() < 0.9 else random.choice(COUNTRIES),
        "hour": random.randint(7, 22),
        "transaction_date": transaction_date.strftime("%Y-%m-%d"),
        "is_international": 0,
    }


def create_anomalous_transaction(transaction_id: int, user_id: int) -> dict:
    """Create a suspicious transaction with uncommon behavior."""
    base_date = datetime(2026, 1, 1)
    transaction_date = base_date + timedelta(days=random.randint(0, 90))

    return {
        "transaction_id": f"TX-{transaction_id:05d}",
        "user_id": f"USER-{user_id:03d}",
        "amount": round(random.uniform(1500, 9000), 2),
        "merchant_category": random.choice(["electronics", "online_shopping"]),
        "country": random.choice(["US", "PT", "ES", "DE"]),
        "hour": random.choice([0, 1, 2, 3, 4, 23]),
        "transaction_date": transaction_date.strftime("%Y-%m-%d"),
        "is_international": 1,
    }


def main() -> None:
    random.seed(42)
    records = []

    transaction_id = 1
    for _ in range(480):
        user_id = random.randint(1, 60)
        records.append(create_normal_transaction(transaction_id, user_id))
        transaction_id += 1

    for _ in range(20):
        user_id = random.randint(1, 60)
        records.append(create_anomalous_transaction(transaction_id, user_id))
        transaction_id += 1

    random.shuffle(records)
    df = pd.DataFrame(records)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)
    print(f"Sample dataset created at: {OUTPUT_PATH}")
    print(f"Rows: {len(df)}")


if __name__ == "__main__":
    main()
