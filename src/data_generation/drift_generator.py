
from pathlib import Path

import numpy as np
import pandas as pd


DRIFT_SCENARIOS = [
    "normal",
    "income_drift",
    "loan_drift",
    "age_drift",
    "default_drift",
    "combined_drift"
]


def generate_drift(
    dataset: pd.DataFrame,
    scenario: str,
    seed: int = 42
) -> pd.DataFrame:

    if scenario not in DRIFT_SCENARIOS:
        raise ValueError(f"Unknown scenario: {scenario}")

    rng = np.random.default_rng(seed)

    drifted = dataset.copy()

    if scenario in ["income_drift", "combined_drift"]:

        drifted["annual_income"] *= rng.uniform(
            1.3, 1.7, len(drifted)
        )

    if scenario in ["loan_drift", "combined_drift"]:

        drifted["loan_amount"] *= rng.uniform(
            1.3, 1.8, len(drifted)
        )

        drifted["debt_to_income"] = (
            drifted["monthly_debt"] /
            (drifted["annual_income"] / 12)
        )

    if scenario in ["age_drift", "combined_drift"]:

        drifted["age"] = np.clip(
            drifted["age"] + rng.integers(5, 16, len(drifted)),
            18, 90
        )

    if scenario in ["default_drift", "combined_drift"]:

        probabilities = np.clip(
            np.where(drifted["target"] == 1, 0.95, 0.25),
            0, 1
        )

        drifted["target"] = rng.binomial(
            1, probabilities
        )

    return drifted


def generate_all_drift_scenarios(
    dataset: pd.DataFrame,
    output_dir="data/drift",
    seed: int = 42
):

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    for scenario in DRIFT_SCENARIOS:

        drifted = generate_drift(
            dataset,
            scenario,
            seed
        )

        scenario_dir = output_path / scenario
        scenario_dir.mkdir(parents=True, exist_ok=True)

        drifted.to_csv(
            scenario_dir / "dataset.csv",
            index=False
        )

        drifted.to_parquet(
            scenario_dir / "dataset.parquet",
            index=False
        )

        print(f"{scenario}: {len(drifted)} rows")


if __name__ == "__main__":

    from src.data_generation.generate_dataset import generate_dataset

    dataset = generate_dataset()

    generate_all_drift_scenarios(dataset)
