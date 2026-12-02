"""Reproducible data preparation entrypoint for RenewIQ."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.app.data_engine.loader import (
    discover_alarm_files,
    discover_scada_files,
    load_failure_logbook,
)


def main() -> None:
    processed_dir = ROOT / "data" / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)

    failures_df, summary = load_failure_logbook(
        ROOT / "data" / "raw" / "failures" / "Combined-Failure-Logbook-2016-2017.xlsx"
    )
    audit_csv = processed_dir / "failure_label_audit.csv"
    failures_df.to_csv(audit_csv, index=False)

    audit_meta = processed_dir / "failure_audit_summary.json"
    audit_meta.write_text(
        json.dumps(
            {
                "total_rows": summary.total_rows,
                "exact_duplicates": summary.exact_duplicates,
                "invalid_timestamps": summary.invalid_timestamps,
                "unknown_components": summary.unknown_components,
                "turbines": summary.turbines,
                "raw_component_counts": summary.raw_component_counts,
                "canonical_component_counts": summary.canonical_component_counts,
                "min_timestamp": summary.min_timestamp,
                "max_timestamp": summary.max_timestamp,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    scada_files = discover_scada_files(
        (str(ROOT / "data" / "scada"), str(ROOT / "data" / "raw" / "scada"))
    )
    alarm_files = discover_alarm_files(ROOT / "data" / "alarms")

    print(f"Formatted failure audit written: {audit_csv} ({summary.total_rows} rows)")
    print(f"Summary metadata written: {audit_meta}")
    print(f"SCADA files discovered: {len(scada_files)}")
    print(f"Alarm files discovered: {len(alarm_files)}")
    if not scada_files:
        print(
            "NOTE: No SCADA files found in data/scada/ or data/raw/scada/. "
            "Add EDP SCADA CSV/Parquet files to enable telemetry cleaning and feature engineering."
        )


if __name__ == "__main__":
    main()
