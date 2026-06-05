# Transaction Anomaly Detection with Python

This project demonstrates how to detect suspicious financial transactions using Python, data preprocessing, business rules, and an unsupervised machine learning model.

The goal is to simulate a real-world fraud monitoring scenario where a company needs to identify unusual transactions based on amount, transaction time, country, merchant category, and international usage.

> This is an educational portfolio project. It uses synthetic data and should not be used as a production fraud detection system.

## Project Overview

Financial institutions, payment platforms, SaaS companies, and e-commerce businesses process thousands of transactions every day. Some transactions may follow unusual patterns, such as very high amounts, purchases during late-night hours, or activity from unexpected countries.

This project applies anomaly detection to identify transactions that should be reviewed by an analyst or support team.

The solution uses:

- Python for data processing
- Pandas for dataset manipulation
- Scikit-learn for machine learning
- Isolation Forest for anomaly detection
- Simple business rules to improve interpretation
- Synthetic transaction data for safe testing

## Repository Structure

```text
transaction-anomaly-detection-python/
│
├── data/
│   └── sample_transactions.csv
│
├── docs/
│   └── project-delivery-ptbr.md
│
├── src/
│   ├── anomaly_detector.py
│   └── generate_sample_data.py
│
├── .gitignore
├── LICENSE
├── README.md
└── requirements.txt
```

## How It Works

The project follows a simple machine learning workflow:

1. Generate a synthetic dataset of financial transactions.
2. Load the dataset using Pandas.
3. Preprocess numeric and categorical features.
4. Train an Isolation Forest model to detect unusual patterns.
5. Add business rule flags to make the output easier to understand.
6. Export the final result with anomaly scores and review status.

## Dataset

The dataset contains synthetic transactions with the following fields:

| Column | Description |
|---|---|
| transaction_id | Unique transaction identifier |
| user_id | Simulated customer/user identifier |
| amount | Transaction value |
| merchant_category | Type of merchant where the transaction happened |
| country | Country where the transaction was processed |
| hour | Hour of the transaction |
| transaction_date | Date of the transaction |
| is_international | Indicates whether the transaction is international |

## Detection Logic

The model uses Isolation Forest, an unsupervised machine learning algorithm commonly used to identify outliers in datasets.

The project also adds business rule signals, including:

- High transaction amount
- Night-time transaction
- International transaction
- Combination of multiple risk indicators

The final output classifies each transaction as:

- `Approved`: transaction follows a regular pattern
- `Review`: transaction should be reviewed due to unusual behavior

## Technologies Used

- Python
- Pandas
- Scikit-learn
- Isolation Forest
- CSV data processing

## How to Run the Project

Clone the repository:

```bash
git clone https://github.com/your-username/transaction-anomaly-detection-python.git
cd transaction-anomaly-detection-python
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate the virtual environment on Windows:

```bash
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Generate the sample dataset:

```bash
python src/generate_sample_data.py
```

Run the anomaly detection script:

```bash
python src/anomaly_detector.py
```

The output file will be generated at:

```text
data/transactions_with_anomalies.csv
```

## Example Output

After running the project, the terminal displays a summary like this:

```text
Transaction Anomaly Detection Summary
---------------------------------------------
Total transactions: 500
Transactions flagged for review: 20
Anomaly rate: 4.00%
```

The generated CSV includes additional columns such as:

- anomaly_score
- is_anomaly
- status
- high_amount_flag
- night_transaction_flag
- foreign_transaction_flag
- risk_reason

## Business Value

This project simulates how anomaly detection can support fraud prevention, customer support, financial operations, and risk analysis.

In a real environment, this type of solution could help teams prioritize suspicious transactions, reduce manual review effort, improve response time, and support decision-making based on data.

## Limitations

This project uses synthetic data and a simplified model. A production-ready solution would require real historical data, labeled fraud cases, stronger validation, feature engineering, monitoring, security controls, and integration with transaction systems.

## Author

Cláudio Menezes de Oliveira Santos

Junior IT Support Analyst focused on Microsoft 365, cloud computing, automation, artificial intelligence, and practical technology projects.
