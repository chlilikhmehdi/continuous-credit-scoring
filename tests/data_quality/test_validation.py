#vérifier que le pipeline de validation retourne le bon statut et détecte les erreurs.
from src.data_generation.generate_dataset import generate_dataset
from src.data_quality.validate_data import validate_dataset


def test_validation_passed():
    df = generate_dataset(1000, 42)

    validated, status, errors = validate_dataset(df)

    assert status == "PASSED"
    assert len(errors) == 0


def test_validation_failed():
    df = generate_dataset(1000, 42)

    df.loc[0, "age"] = 10

    validated, status, errors = validate_dataset(df)

    assert status == "FAILED"
    assert len(errors) > 0
