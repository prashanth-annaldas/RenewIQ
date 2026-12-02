"""Dataset loaders for failure logbooks, SCADA telemetry, and alarm logs."""

from __future__ import annotations

from pathlib import Path
from typing import List

import pandas as pd

from .validation import FailureAuditSummary, validate_and_format_failures


def load_failure_logbook(
    path: str | Path = "data/raw/failures/Combined-Failure-Logbook-2016-2017.xlsx",
) -> tuple[pd.DataFrame, FailureAuditSummary]:
    """Load and format the raw failure logbook Excel/CSV file."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Failure logbook not found: {file_path.resolve()}")

    if file_path.suffix.lower() in {".xlsx", ".xls"}:
        xls = pd.ExcelFile(file_path)
        frames: List[pd.DataFrame] = []
        for sheet in xls.sheet_names:
            df = pd.read_excel(xls, sheet_name=sheet)
            if not df.empty:
                df["source_sheet"] = sheet
                frames.append(df)
        if not frames:
            raise ValueError(f"No non-empty sheets found in {file_path}")
        raw_df = pd.concat(frames, ignore_index=True)
    elif file_path.suffix.lower() == ".csv":
        raw_df = pd.read_csv(file_path)
    else:
        raise ValueError(f"Unsupported failure logbook format: {file_path.suffix}")

    return validate_and_format_failures(raw_df)


def discover_scada_files(
    scada_dirs: tuple[str, ...] = ("data/scada", "data/raw/scada"),
) -> List[Path]:
    """Return sorted SCADA CSV/Parquet files if present."""
    found: List[Path] = []
    for d in scada_dirs:
        p = Path(d)
        if p.exists() and p.is_dir():
            for ext in ("*.csv", "*.parquet"):
                found.extend(p.glob(ext))
    return sorted(set(found))


def discover_alarm_files(alarm_dir: str | Path = "data/alarms") -> List[Path]:
    """Return sorted alarm/event log files if present."""
    p = Path(alarm_dir)
    if not p.exists() or not p.is_dir():
        return []
    found: List[Path] = []
    for ext in ("*.csv", "*.xlsx", "*.parquet"):
        found.extend(p.glob(ext))
    return sorted(set(found))
