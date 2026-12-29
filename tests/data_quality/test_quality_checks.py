#tester les contrôles statistiques : valeurs manquantes, doublons, outliers et distribution de la cible.
from src.data_generation.generate_dataset import generate_dataset

from src.data_quality.quality_checks import (
    check_missing_values,
    check_duplicates,
    check_outliers,
    check_target_distribution,
    run_quality_checks
)


def test_missing_values():
    df = generate_dataset(1000, 42)

    result = check_missing_values(df)

    assert result["total_missing_values"] == 0


def test_duplicates():
    df = generate_dataset(1000, 42)

    result = check_duplicates(df)

    assert result["duplicate_rows"] == 0
    assert result["duplicate_customer_ids"] == 0


def test_outliers():
    df = generate_dataset(1000, 42)

    result = check_outliers(df)

    assert "annual_income" in result
    assert "loan_amount" in result


def test_target_distribution():
    df = generate_dataset(1000, 42)

    result = check_target_distribution(df)

    assert len(result["class_distribution"]) == 2


def test_all_quality_checks():
    df = generate_dataset(1000, 42)

    result = run_quality_checks(df)

    assert "missing_values" in result
    assert "duplicates" in result
    assert "outliers" in result
    assert "target_distribution" in result
