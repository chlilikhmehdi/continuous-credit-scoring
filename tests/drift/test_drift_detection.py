import json

from src.drift.drift_detection import detect_drift
from src.drift.drift_decision import make_decision
from src.drift.drift_report import generate_report


def test_normal_scenario_has_low_drift():
    result = detect_drift(
        current_path="data/drift/normal/dataset.csv"
    )

    assert result["features_tested"] == 7
    assert result["current_rows"] == 50000
    assert result["drift_percentage"] < 100


def test_age_drift_is_detected():
    result = detect_drift(
        current_path="data/drift/age_drift/dataset.csv"
    )

    assert "age" in result["drifted_features"]


def test_combined_drift_is_detected():
    result = detect_drift(
        current_path="data/drift/combined_drift/dataset.csv"
    )

    assert result["feature_drift_detected"] is True
    assert len(result["drifted_features"]) >= 1


def test_decision_requires_confirmed_labels():
    result = make_decision(labels_confirmed=False)

    assert result["should_retrain"] is False
    assert result["labels_available"] is False


def test_decision_can_be_eligible_with_simulated_labels():
    result = make_decision(labels_confirmed=True)

    assert result["should_retrain"] is True
    assert result["production_promotion_authorized"] is False


def test_html_report_is_generated():
    output = generate_report()
    assert output.exists()
    assert output.stat().st_size > 0
