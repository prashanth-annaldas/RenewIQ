"""Schema validation, label mapping, and data-quality checks for RenewIQ."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import pandas as pd

# Explicit mapping from raw EDP failure logbook labels to canonical 4-class taxonomy.
# Documented in docs/data_dictionary.md and docs/decisions.md.
COMPONENT_MAP: Dict[str, str] = {
    "HYDRAULIC_GROUP": "hydraulic",
    "GENERATOR": "generator",
    "GENERATOR_BEARING": "generator",
    "GEARBOX": "gearbox",
    "TRANSFORMER": "transformer",
}

REQUIRED_FAILURE_COLUMNS: List[str] = [
    "turbine_id",
    "component",
    "timestamp",
    "remarks",
]


@dataclass(frozen=True)
class FailureAuditSummary:
    """Summary statistics produced after validating a failure logbook."""

    total_rows: int
    exact_duplicates: int
    invalid_timestamps: int
    unknown_components: List[str]
    turbines: Dict[str, int]
    raw_component_counts: Dict[str, int]
    canonical_component_counts: Dict[str, int]
    min_timestamp: str
    max_timestamp: str


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with stripped, lowercased, snake_case column names."""
    out = df.copy()
    out.columns = [str(c).strip().lower().replace(" ", "_") for c in out.columns]
    return out


def validate_and_format_failures(df: pd.DataFrame) -> tuple[pd.DataFrame, FailureAuditSummary]:
    """Validate, normalize, and format raw failure logbook records.

    Preserves raw component labels (`component_raw`) alongside canonical
    `component` labels mapped via `COMPONENT_MAP`, parses timestamps to UTC,
    drops exact duplicates on `(turbine_id, component_raw, timestamp)`,
    and sorts chronologically.
    """
    formatted = normalize_columns(df)

    missing = [col for col in REQUIRED_FAILURE_COLUMNS if col not in formatted.columns]
    if missing:
        raise ValueError(
            f"Missing required failure logbook columns: {missing}. "
            f"Found: {formatted.columns.tolist()}"
        )

    formatted["turbine_id"] = (
        formatted["turbine_id"].astype(str).str.strip().str.upper()
    )
    formatted["component_raw"] = (
        formatted["component"].astype(str).str.strip().str.upper()
    )
    formatted["remarks"] = formatted["remarks"].fillna("").astype(str).str.strip()
    formatted["timestamp"] = pd.to_datetime(
        formatted["timestamp"], errors="coerce", utc=True
    )

    invalid_ts = int(formatted["timestamp"].isna().sum())
    if invalid_ts > 0:
        raise ValueError(f"Found {invalid_ts} invalid failure timestamps.")

    unknown_components = sorted(
        set(formatted["component_raw"].unique()) - set(COMPONENT_MAP.keys())
    )
    formatted["component"] = (
        formatted["component_raw"].map(COMPONENT_MAP).fillna("unknown")
    )

    dedup_key = ["turbine_id", "component_raw", "timestamp"]
    exact_dups = int(formatted.duplicated(subset=dedup_key).sum())
    if exact_dups > 0:
        formatted = formatted.drop_duplicates(subset=dedup_key, keep="first")

    formatted = formatted.sort_values("timestamp").reset_index(drop=True)
    formatted.insert(0, "event_id", [f"FAIL-{i + 1:03d}" for i in range(len(formatted))])

    ordered_cols = [
        "event_id",
        "turbine_id",
        "timestamp",
        "component",
        "component_raw",
        "remarks",
    ]
    extra_cols = [c for c in formatted.columns if c not in ordered_cols]
    formatted = formatted[ordered_cols + extra_cols]

    summary = FailureAuditSummary(
        total_rows=len(formatted),
        exact_duplicates=exact_dups,
        invalid_timestamps=invalid_ts,
        unknown_components=unknown_components,
        turbines=formatted["turbine_id"].value_counts().to_dict(),
        raw_component_counts=formatted["component_raw"].value_counts().to_dict(),
        canonical_component_counts=formatted["component"].value_counts().to_dict(),
        min_timestamp=formatted["timestamp"].min().isoformat(),
        max_timestamp=formatted["timestamp"].max().isoformat(),
    )
    return formatted, summary
