#centraliser les résultats de qualité et générer automatiquement un rapport JSON dans reports/data_quality_report.json.
import json
from pathlib import Path
from datetime import datetime, timezone

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[2]
REPORT_DIR = ROOT_DIR / "reports"


def generate_quality_report(
    df: pd.DataFrame,
    validation_status: str,
    validation_errors: list,
    quality_results: dict
) -> dict:

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "rows": int(df.shape[0]),
            "columns": int(df.shape[1]),
            "column_names": df.columns.tolist()
        },
        "validation": {
            "status": validation_status,
            "errors": validation_errors
        },
        "quality_checks": quality_results
    }

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    report_path = REPORT_DIR / "data_quality_report.json"

    with open(report_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, ensure_ascii=False)

    print(f"Quality report saved: {report_path}")

    return report
