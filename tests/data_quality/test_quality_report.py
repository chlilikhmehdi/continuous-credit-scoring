#vérifier que le rapport JSON est correctement généré et contient les informations attendues.
import json

from src.data_generation.generate_dataset import generate_dataset
from src.data_quality.quality_checks import run_quality_checks
from src.data_quality.quality_report import generate_quality_report


def test_quality_report(tmp_path, monkeypatch):

    import src.data_quality.quality_report as report_module

    monkeypatch.setattr(
        report_module,
        "REPORT_DIR",
        tmp_path
    )

    df = generate_dataset(1000, 42)

    quality_results = run_quality_checks(df)

    report = generate_quality_report(
        df,
        "PASSED",
        [],
        quality_results
    )

    report_path = tmp_path / "data_quality_report.json"

    assert report_path.exists()

    with open(report_path, encoding="utf-8") as file:
        saved_report = json.load(file)

    assert saved_report["dataset"]["rows"] == 1000
    assert saved_report["validation"]["status"] == "PASSED"
    assert "quality_checks" in saved_report
