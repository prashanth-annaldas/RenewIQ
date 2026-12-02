"""Unit tests for failure logbook formatting, label mapping, and validation."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
# pyrefly: ignore[missing-import]
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.app.data_engine.loader import load_failure_logbook
from backend.app.data_engine.validation import (
    COMPONENT_MAP,
    validate_and_format_failures,
)


def test_real_failure_logbook_formatting() -> None:
    df, summary = load_failure_logbook(
        ROOT / "data" / "raw" / "failures" / "Combined-Failure-Logbook-2016-2017.xlsx"
    )
    assert summary.total_rows == 28
    assert summary.exact_duplicates == 0
    assert summary.invalid_timestamps == 0
    assert summary.unknown_components == []
    assert df["event_id"].iloc[0] == "FAIL-001"
    assert df["event_id"].iloc[-1] == "FAIL-028"
    assert df["timestamp"].is_monotonic_increasing
    assert set(df["component"].unique()) == {"hydraulic", "generator", "gearbox", "transformer"}
    assert set(df["turbine_id"].unique()) == {"T01", "T06", "T07", "T09", "T11"}


def test_duplicate_and_whitespace_normalization() -> None:
    raw = pd.DataFrame(
        [
            {
                "Turbine_ID": " t07 ",
                "Component": "generator_bearing ",
                "Timestamp": "2016-06-07 16:59:00",
                "Remarks": " High temp ",
            },
            {
                "Turbine_ID": "T07",
                "Component": "GENERATOR_BEARING",
                "Timestamp": "2016-06-07 16:59:00",
                "Remarks": "High temp",
            },
        ]
    )
    formatted, summary = validate_and_format_failures(raw)
    assert summary.exact_duplicates == 1
    assert summary.total_rows == 1
    assert formatted.loc[0, "turbine_id"] == "T07"
    assert formatted.loc[0, "component"] == COMPONENT_MAP["GENERATOR_BEARING"]
    assert formatted.loc[0, "component_raw"] == "GENERATOR_BEARING"


def test_invalid_timestamp_raises() -> None:
    raw = pd.DataFrame(
        [
            {
                "Turbine_ID": "T01",
                "Component": "GEARBOX",
                "Timestamp": "not-a-timestamp",
                "Remarks": "test",
            }
        ]
    )
    with pytest.raises(ValueError, match="invalid failure timestamps"):
        validate_and_format_failures(raw)


def test_unknown_component_flagged_without_crashing() -> None:
    raw = pd.DataFrame(
        [
            {
                "Turbine_ID": "T01",
                "Component": "ROTOR_BLADE",
                "Timestamp": "2017-01-01 00:00:00",
                "Remarks": "test",
            }
        ]
    )
    formatted, summary = validate_and_format_failures(raw)
    assert summary.unknown_components == ["ROTOR_BLADE"]
    assert formatted.loc[0, "component"] == "unknown"
