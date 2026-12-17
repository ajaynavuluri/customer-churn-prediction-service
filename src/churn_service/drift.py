"""Generate an HTML data drift report from reference and current CSV data."""

from __future__ import annotations

import argparse
from pathlib import Path

from evidently.metric_preset import DataDriftPreset
from evidently.report import Report

from churn_service.data import load_dataset, split_features_target


def create_drift_report(
    reference_path: str | Path,
    current_path: str | Path,
    output_path: str | Path = "reports/data_drift.html",
) -> Path:
    reference, _ = split_features_target(load_dataset(reference_path, download=False))
    current, _ = split_features_target(load_dataset(current_path, download=False))
    report = Report(metrics=[DataDriftPreset()])
    report.run(reference_data=reference, current_data=current)

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    report.save_html(str(destination))
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, help="Reference Telco CSV")
    parser.add_argument("--current", required=True, help="Current Telco-shaped CSV")
    parser.add_argument("--output", default="reports/data_drift.html")
    args = parser.parse_args()
    print(create_drift_report(args.reference, args.current, args.output))
