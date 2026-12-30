import json
from pathlib import Path

import pandas as pd

from src.models.model_config import ROOT_DIR


REPORT_DIR = ROOT_DIR / "reports" / "drift"
INPUT_PATH = REPORT_DIR / "drift_results.json"
OUTPUT_PATH = REPORT_DIR / "drift_report.html"


def generate_report(input_path=INPUT_PATH, output_path=OUTPUT_PATH):
    input_path = Path(input_path)

    if not input_path.exists():
        raise FileNotFoundError(
            f"Drift results not found: {input_path}. "
            "Run drift_detection.py first."
        )

    data = json.loads(input_path.read_text(encoding="utf-8"))
    features = pd.DataFrame(data["features"])

    status = (
        "DRIFT DETECTED"
        if data["feature_drift_detected"]
        else "NO SIGNIFICANT FEATURE DRIFT"
    )

    target = data["target_drift"]
    target_status = (
        "Unavailable"
        if not target["available"]
        else (
            "Drift detected"
            if target["drift_detected"]
            else "No significant drift"
        )
    )

    table = features.to_html(
        index=False,
        classes="data",
        border=0,
        float_format=lambda x: f"{x:.5f}",
    )

    html = f"""
    <!DOCTYPE html>
    <html lang="en">
    <head>
      <meta charset="UTF-8">
      <title>Credit Scoring - Drift Report</title>
      <style>
        body {{ font-family: Arial, sans-serif; margin: 40px; color: #222; }}
        h1, h2 {{ color: #17365d; }}
        .summary {{ padding: 18px; background: #f2f5f9; margin: 20px 0; }}
        .data {{ border-collapse: collapse; width: 100%; font-size: 13px; }}
        .data th, .data td {{ border: 1px solid #ddd; padding: 9px; }}
        .data th {{ background: #17365d; color: white; }}
        .data tr:nth-child(even) {{ background: #f5f5f5; }}
      </style>
    </head>
    <body>
      <h1>Credit Scoring - Data Drift Report</h1>
      <p>Generated at: {data["generated_at"]}</p>

      <div class="summary">
        <h2>{status}</h2>
        <p>Reference observations: {data["reference_rows"]}</p>
        <p>Current observations: {data["current_rows"]}</p>
        <p>Features tested: {data["features_tested"]}</p>
        <p>Drifted features: {data["drifted_features_count"]}</p>
        <p>Drift percentage: {data["drift_percentage"]:.2f}%</p>
        <p>Target distribution: {target_status}</p>
      </div>

      <h2>Feature-level statistical results</h2>
      {table}

      <h2>Conclusion</h2>
      <p>
        Drift detection is a monitoring signal. It does not automatically
        authorize model retraining or production promotion.
        Retraining requires sufficient observations, available labels,
        validation, model comparison and a successful Quality Gate.
      </p>
    </body>
    </html>
    """

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    Path(output_path).write_text(html, encoding="utf-8")

    print(f"HTML report generated: {output_path}")
    return output_path


if __name__ == "__main__":
    generate_report()
