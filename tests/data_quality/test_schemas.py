#vérifier que le schéma Pandera accepte les données correctes et rejette les données invalides.
import pytest
import pandera as pa

from src.data_generation.generate_dataset import generate_dataset
from src.data_quality.schemas import validate_schema


def test_valid_dataset():
    df = generate_dataset(1000, 42)

    validated = validate_schema(df)

    assert len(validated) == 1000


def test_invalid_target():
    df = generate_dataset(1000, 42)

    df.loc[0, "target"] = 5

    with pytest.raises(pa.errors.SchemaErrors):
        validate_schema(df)


def test_negative_income():
    df = generate_dataset(1000, 42)

    df.loc[0, "annual_income"] = -5000

    with pytest.raises(pa.errors.SchemaErrors):
        validate_schema(df)


def test_missing_column():
    df = generate_dataset(1000, 42)

    df = df.drop(columns=["loan_amount"])

    with pytest.raises(pa.errors.SchemaErrors):
        validate_schema(df)
