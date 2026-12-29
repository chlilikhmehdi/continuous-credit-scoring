
import pandas as pd

from src.data_generation.generate_dataset import generate_dataset
from src.data_generation.drift_generator import (
    generate_drift,
    DRIFT_SCENARIOS
)
from src.data_generation.event_generator import generate_events


def test_dataset_generation():

    df = generate_dataset(1000, 42)

    assert len(df) == 1000
    assert df["customer_id"].is_unique
    assert df["target"].isin([0, 1]).all()
    assert not df.isnull().any().any()


def test_reproducibility():

    df1 = generate_dataset(1000, 42)
    df2 = generate_dataset(1000, 42)

    pd.testing.assert_frame_equal(df1, df2)


def test_target_distribution():

    df = generate_dataset(5000, 42)

    assert df["target"].nunique() == 2


def test_drift_scenarios():

    df = generate_dataset(1000, 42)

    for scenario in DRIFT_SCENARIOS:

        drifted = generate_drift(df, scenario, 42)

        assert len(drifted) == len(df)
        assert drifted["target"].isin([0, 1]).all()


def test_event_generation():

    df = generate_dataset(1000, 42)

    events = generate_events(df, 500, 42)

    assert len(events) == 500
    assert events["event_id"].is_unique
    assert events["customer_id"].isin(df["customer_id"]).all()
