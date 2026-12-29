
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.data_generation.generate_customers import generate_customers
from src.data_generation.generate_loans import generate_loans
from src.data_generation.generate_transactions import generate_transactions
from src.data_generation.generate_labels import generate_labels


SEED = 42
N_CUSTOMERS = 50000

ROOT_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT_DIR / "data" / "raw"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"


def generate_dataset(n_customers=N_CUSTOMERS, seed=SEED):

    customers = generate_customers(n_customers, seed)
    loans = generate_loans(customers, seed + 1)
    transactions = generate_transactions(customers, loans, seed + 2)
    labels = generate_labels(
        customers, loans, transactions, seed + 3
    )

    dataset = (
        customers
        .merge(loans, on="customer_id")
        .merge(transactions, on="customer_id")
        .merge(labels, on="customer_id")
    )

    dataset = dataset.replace([np.inf, -np.inf], np.nan)

    if dataset.isnull().any().any():
        raise ValueError("Dataset contains missing values.")

    return dataset


def save_dataset(dataset):

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    dataset.to_csv(
        RAW_DIR / "historical_customers.csv",
        index=False
    )

    dataset.to_parquet(
        RAW_DIR / "historical_customers.parquet",
        index=False
    )

    train, temp = train_test_split(
        dataset,
        test_size=0.30,
        random_state=SEED,
        stratify=dataset["target"]
    )

    validation, test = train_test_split(
        temp,
        test_size=0.50,
        random_state=SEED,
        stratify=temp["target"]
    )

    train.to_csv(PROCESSED_DIR / "train.csv", index=False)
    validation.to_csv(PROCESSED_DIR / "validation.csv", index=False)
    test.to_csv(PROCESSED_DIR / "test.csv", index=False)

    print(f"Historical dataset: {len(dataset)} rows")
    print(f"Train: {len(train)}")
    print(f"Validation: {len(validation)}")
    print(f"Test: {len(test)}")
    print("\nTarget distribution:")
    print(dataset["target"].value_counts(normalize=True))


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--customers", type=int, default=N_CUSTOMERS)
    parser.add_argument("--seed", type=int, default=SEED)

    args = parser.parse_args()

    dataset = generate_dataset(args.customers, args.seed)
    save_dataset(dataset)

