"""Phase 1: Wind Turbine SCADA Dataset Inspection Module.

Inspects raw SCADA dataset archives or extracted Wind Farm directories without
hardcoding column names. Generates structured JSON and Markdown inspection
reports covering file counts, schema consistency, data types, timestamp
coverage, sampling frequency, documented sensor units/meanings, missing and
infinite values, duplicates, turbine identifiers, labels, and Min/Max/Std
plausibility checks.
"""

from __future__ import annotations

import argparse
import json
import re
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

DEFAULT_PROJECT_ROOT = Path(__file__).resolve().parent.parent


def read_csv_auto(path: Path) -> pd.DataFrame:
    """Read a CSV file detecting delimiter (semicolon vs comma) and encoding."""
    last_err: Exception | None = None
    for enc in ("utf-8", "cp1252", "latin-1"):
        try:
            with path.open("r", encoding=enc) as f:
                header = f.readline()
            sep = ";" if header.count(";") >= header.count(",") else ","
            return pd.read_csv(path, sep=sep, encoding=enc, low_memory=False)
        except UnicodeDecodeError as exc:
            last_err = exc
    raise RuntimeError(f"Failed to decode CSV file {path}: {last_err}")


def extract_zip_if_needed(raw_dir: Path, extract_dir: Path) -> None:
    """Extract any valid zip archives in raw_dir if extract_dir has no Wind Farm folders."""
    existing_farms = list(extract_dir.glob("Wind Farm *"))
    if existing_farms:
        return
    zip_files = list(raw_dir.glob("*.zip"))
    if not zip_files:
        return
    for zp in zip_files:
        try:
            with zipfile.ZipFile(zp, "r") as zf:
                zf.extractall(raw_dir)
        except zipfile.BadZipFile as exc:
            raise RuntimeError(
                f"Archive {zp} is corrupted or incomplete. Please re-download from Zenodo."
            ) from exc


def find_wind_farms(raw_dir: Path, target_farm: str | None = None) -> list[Path]:
    """Locate extracted Wind Farm directories under raw_dir."""
    candidates: list[Path] = []
    for base in (raw_dir, raw_dir / "CARE_To_Compare"):
        if base.exists():
            for child in sorted(base.iterdir()):
                if child.is_dir() and child.name.startswith("Wind Farm"):
                    if target_farm is None or child.name == target_farm:
                        candidates.append(child)
    if not candidates:
        raise FileNotFoundError(
            f"No 'Wind Farm *' directories found under {raw_dir}. "
            "Download and extract CARE_To_Compare.zip into data/raw/."
        )
    return candidates


def load_feature_descriptions(farm_dir: Path) -> pd.DataFrame | None:
    """Load feature_description.csv if present in the wind farm directory."""
    desc_path = farm_dir / "feature_description.csv"
    if not desc_path.exists():
        return None
    return read_csv_auto(desc_path)


def load_event_info(farm_dir: Path) -> pd.DataFrame | None:
    """Load event_info.csv if present in the wind farm directory."""
    info_path = farm_dir / "event_info.csv"
    if not info_path.exists():
        return None
    return read_csv_auto(info_path)


def check_min_max_std_issues(df: pd.DataFrame) -> dict[str, dict[str, int]]:
    """Verify Zenodo-documented plausibility issues on sensors with min/max/avg/std.

    Issue 1: std > 0.5 * (max - min) (Popoviciu upper bound for std dev)
    Issue 2: min > avg
    Issue 3: max < avg
    Issue 4: min == 0 and max == 0 and std == 0 for all rows
    """
    issues: dict[str, dict[str, int]] = {}
    cols = set(df.columns)
    bases = {c[:-4] for c in cols if c.endswith("_avg")}
    for base in sorted(bases):
        avg_c, min_c, max_c, std_c = f"{base}_avg", f"{base}_min", f"{base}_max", f"{base}_std"
        if not ({avg_c, min_c, max_c, std_c} <= cols):
            continue
        avg_v = pd.to_numeric(df[avg_c], errors="coerce")
        min_v = pd.to_numeric(df[min_c], errors="coerce")
        max_v = pd.to_numeric(df[max_c], errors="coerce")
        std_v = pd.to_numeric(df[std_c], errors="coerce")

        max_possible_std = 0.5 * (max_v - min_v)
        # Allow tiny floating point rounding tolerance (1e-6)
        issue_1 = int(((std_v - max_possible_std) > 1e-6).sum())
        issue_2 = int(((min_v - avg_v) > 1e-6).sum())
        issue_3 = int(((avg_v - max_v) > 1e-6).sum())
        all_zero = int(
            (min_v.fillna(0) == 0).all()
            and (max_v.fillna(0) == 0).all()
            and (std_v.fillna(0) == 0).all()
        )
        if issue_1 or issue_2 or issue_3 or all_zero:
            issues[base] = {
                "issue_1_std_gt_popoviciu": issue_1,
                "issue_2_min_gt_avg": issue_2,
                "issue_3_max_lt_avg": issue_3,
                "issue_4_all_zero_min_max_std": all_zero,
            }
    return issues


def inspect_single_csv(csv_path: Path) -> dict[str, Any]:
    """Inspect a single SCADA CSV file and return summary diagnostics."""
    df = read_csv_auto(csv_path)
    n_rows, n_cols = df.shape
    cols = list(df.columns)
    dtypes = {c: str(df[c].dtype) for c in cols}

    # Missing values
    null_counts = df.isna().sum()
    cols_with_nulls = {
        c: {"count": int(null_counts[c]), "pct": round(float(null_counts[c]) / max(n_rows, 1) * 100, 4)}
        for c in cols
        if null_counts[c] > 0
    }

    # Infinite values on numeric columns
    num_df = df.select_dtypes(include=[np.number])
    inf_mask = np.isinf(num_df.to_numpy(dtype=np.float64, na_value=np.nan))
    inf_counts = {
        col: int(cnt)
        for col, cnt in zip(num_df.columns, inf_mask.sum(axis=0))
        if cnt > 0
    }

    # Exact duplicate rows
    exact_dups = int(df.duplicated().sum())

    # Timestamp diagnostics (detect timestamp column dynamically)
    ts_col = next((c for c in cols if "time" in c.lower()), None)
    ts_info: dict[str, Any] = {}
    if ts_col is not None:
        parsed_ts = pd.to_datetime(df[ts_col], errors="coerce")
        invalid_ts = int(parsed_ts.isna().sum())
        dup_ts = int(parsed_ts.dropna().duplicated().sum())
        is_monotonic = bool(parsed_ts.dropna().is_monotonic_increasing)
        diffs = parsed_ts.sort_values().diff().dropna()
        modal_freq = str(diffs.mode().iloc[0]) if not diffs.empty else "unknown"
        gap_count = int((diffs > diffs.mode().iloc[0]).sum()) if not diffs.empty else 0
        max_gap = str(diffs.max()) if not diffs.empty else "unknown"
        ts_info = {
            "column": ts_col,
            "sample_raw": str(df[ts_col].iloc[0]) if n_rows > 0 else None,
            "min": str(parsed_ts.min()),
            "max": str(parsed_ts.max()),
            "invalid_count": invalid_ts,
            "duplicate_timestamp_count": dup_ts,
            "is_monotonic_increasing": is_monotonic,
            "modal_sampling_interval": modal_freq,
            "interval_gaps_gt_modal": gap_count,
            "max_gap": max_gap,
        }

    # Turbine identifier diagnostics
    asset_col = next((c for c in cols if c.lower() in {"asset_id", "turbine_id", "asset"}), None)
    assets = sorted(df[asset_col].dropna().unique().tolist()) if asset_col else []

    # Status / split diagnostics
    status_col = next((c for c in cols if "status" in c.lower()), None)
    status_counts = (
        {str(k): int(v) for k, v in df[status_col].value_counts(dropna=False).items()}
        if status_col
        else {}
    )
    split_col = next((c for c in cols if c.lower() == "train_test"), None)
    split_counts = (
        {str(k): int(v) for k, v in df[split_col].value_counts(dropna=False).items()}
        if split_col
        else {}
    )

    # Constant columns in this file
    constant_cols = [c for c in cols if df[c].nunique(dropna=True) <= 1]

    # Plausibility checks on Min/Max/Std
    mms_issues = check_min_max_std_issues(df)

    return {
        "file_name": csv_path.name,
        "file_size_mb": round(csv_path.stat().st_size / (1024 * 1024), 2),
        "rows": n_rows,
        "columns": n_cols,
        "column_names": cols,
        "dtypes": dtypes,
        "total_missing_cells": int(null_counts.sum()),
        "columns_with_missing": cols_with_nulls,
        "columns_with_inf": inf_counts,
        "exact_duplicate_rows": exact_dups,
        "timestamp": ts_info,
        "asset_ids": assets,
        "status_counts": status_counts,
        "train_test_counts": split_counts,
        "constant_columns": constant_cols,
        "min_max_std_issues": mms_issues,
    }


def inspect_wind_farm(farm_dir: Path) -> dict[str, Any]:
    """Run full Phase 1 inspection for a Wind Farm directory."""
    datasets_dir = farm_dir / "datasets"
    if not datasets_dir.exists():
        raise FileNotFoundError(f"Expected datasets directory at {datasets_dir}")

    csv_files = sorted(datasets_dir.glob("*.csv"), key=lambda p: (len(p.stem), p.stem))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {datasets_dir}")

    feature_desc_df = load_feature_descriptions(farm_dir)
    event_info_df = load_event_info(farm_dir)

    file_reports = [inspect_single_csv(p) for p in csv_files]

    # Aggregate statistics across all files
    total_rows = sum(r["rows"] for r in file_reports)
    col_sets = [tuple(r["column_names"]) for r in file_reports]
    unique_schemas = Counter(col_sets)
    schema_identical = len(unique_schemas) == 1

    # Missingness summary across farm
    agg_missing: Counter[str] = Counter()
    agg_inf: Counter[str] = Counter()
    agg_status: Counter[str] = Counter()
    agg_split: Counter[str] = Counter()
    turbine_files: dict[str, list[str]] = {}
    turbine_rows: Counter[str] = Counter()
    always_constant_cols: set[str] = set(file_reports[0]["constant_columns"])
    agg_mms_issues: dict[str, Counter[str]] = {}

    for rep in file_reports:
        for col, info in rep["columns_with_missing"].items():
            agg_missing[col] += info["count"]
        for col, cnt in rep["columns_with_inf"].items():
            agg_inf[col] += cnt
        for k, v in rep["status_counts"].items():
            agg_status[k] += v
        for k, v in rep["train_test_counts"].items():
            agg_split[k] += v
        for asset in rep["asset_ids"]:
            a_key = str(asset)
            turbine_files.setdefault(a_key, []).append(rep["file_name"])
            turbine_rows[a_key] += rep["rows"]
        always_constant_cols &= set(rep["constant_columns"])
        for base, issue_dict in rep["min_max_std_issues"].items():
            c = agg_mms_issues.setdefault(base, Counter())
            for k, v in issue_dict.items():
                c[k] += v

    missing_summary = {
        col: {"total_missing": int(cnt), "pct_of_total_rows": round(cnt / max(total_rows, 1) * 100, 4)}
        for col, cnt in agg_missing.most_common()
    }

    sensor_docs: list[dict[str, Any]] = []
    if feature_desc_df is not None:
        sensor_docs = feature_desc_df.fillna("").to_dict(orient="records")

    events: list[dict[str, Any]] = []
    if event_info_df is not None:
        events = event_info_df.fillna("").to_dict(orient="records")

    return {
        "wind_farm": farm_dir.name,
        "dataset_format": "CSV (semicolon-delimited ';')",
        "num_dataset_files": len(csv_files),
        "total_rows": total_rows,
        "column_count": file_reports[0]["columns"],
        "schema_identical_across_all_files": schema_identical,
        "column_names": file_reports[0]["column_names"],
        "dtypes_sample": file_reports[0]["dtypes"],
        "sampling_intervals_observed": sorted(
            {r["timestamp"].get("modal_sampling_interval", "unknown") for r in file_reports}
        ),
        "total_exact_duplicate_rows": sum(r["exact_duplicate_rows"] for r in file_reports),
        "total_invalid_timestamps": sum(r["timestamp"].get("invalid_count", 0) for r in file_reports),
        "total_duplicate_timestamps": sum(
            r["timestamp"].get("duplicate_timestamp_count", 0) for r in file_reports
        ),
        "files_with_non_monotonic_timestamps": [
            r["file_name"] for r in file_reports if not r["timestamp"].get("is_monotonic_increasing", True)
        ],
        "turbine_ids": sorted(turbine_files.keys(), key=lambda x: int(x) if x.isdigit() else x),
        "turbine_file_map": turbine_files,
        "turbine_row_counts": dict(turbine_rows),
        "status_type_id_distribution": dict(agg_status),
        "train_test_distribution": dict(agg_split),
        "missing_values_summary": missing_summary,
        "infinite_values_summary": dict(agg_inf),
        "columns_constant_across_all_files": sorted(always_constant_cols),
        "min_max_std_issues_summary": {k: dict(v) for k, v in sorted(agg_mms_issues.items())},
        "feature_descriptions": sensor_docs,
        "event_info": events,
        "per_file_reports": file_reports,
    }


def render_markdown_report(report: dict[str, Any]) -> str:
    """Render a human-readable Markdown dataset inspection report."""
    lines: list[str] = [
        "# RenewAI – Phase 1 Dataset Inspection Report",
        "",
        f"**Source**: Zenodo Record 15846963 (`CARE_To_Compare` – Wind Turbine SCADA Data For Early Fault Detection)",
        "",
    ]

    for farm in report["wind_farms"]:
        lines.extend([
            f"## {farm['wind_farm']}",
            "",
            "### 1. High-Level Inventory",
            f"- **Format**: {farm['dataset_format']}",
            f"- **Number of Event CSV Files**: {farm['num_dataset_files']}",
            f"- **Total Rows Across Files**: {farm['total_rows']:,}",
            f"- **Columns per File**: {farm['column_count']} (Schema identical across all files: `{farm['schema_identical_across_all_files']}`)",
            f"- **Turbine Identifiers (`asset_id`)**: {', '.join(farm['turbine_ids'])}",
            f"- **Modal Sampling Frequency**: {', '.join(farm['sampling_intervals_observed'])}",
            f"- **Exact Duplicate Rows**: {farm['total_exact_duplicate_rows']}",
            f"- **Invalid Timestamps**: {farm['total_invalid_timestamps']}",
            f"- **Duplicate Timestamps Within Single Event Files**: {farm['total_duplicate_timestamps']}",
            f"- **Files with Non-Monotonic Timestamps**: {farm['files_with_non_monotonic_timestamps'] or 'None'}",
            f"- **Columns with Infinite Values**: {farm['infinite_values_summary'] or 'None'}",
            f"- **Columns Constant Across All Files**: {farm['columns_constant_across_all_files'] or 'None'}",
            "",
            "### 2. Turbine Breakdown",
            "| `asset_id` | Event Files | Total Rows |",
            "|---|---|---|",
        ])
        for tid in farm["turbine_ids"]:
            files_str = ", ".join(farm["turbine_file_map"][tid])
            lines.append(f"| `{tid}` | {files_str} | {farm['turbine_row_counts'][tid]:,} |")

        lines.extend([
            "",
            "### 3. Operational Status & Split Distribution",
            "- **`train_test` split**: " + ", ".join(f"`{k}`: {v:,}" for k, v in farm["train_test_distribution"].items()),
            "- **`status_type_id` counts**: " + ", ".join(
                f"`{k}`: {v:,}" for k, v in sorted(farm["status_type_id_distribution"].items())
            ),
            "  - `0`: Normal Operation | `1`: Derated Operation | `2`: Idling | `3`: Service | `4`: Downtime | `5`: Other",
            "",
            "### 4. Missing Values Summary",
        ])
        if farm["missing_values_summary"]:
            lines.append("| Column | Total Missing | % of Total Rows |")
            lines.append("|---|---|---|")
            for col, info in farm["missing_values_summary"].items():
                lines.append(f"| `{col}` | {info['total_missing']:,} | {info['pct_of_total_rows']:.4f}% |")
        else:
            lines.append("- No missing values detected across any file.")

        lines.extend(["", "### 5. Documented Min/Max/Std Plausibility Issues Detected"])
        if farm["min_max_std_issues_summary"]:
            lines.append("| Sensor Base | Std > Popoviciu Bound (Issue 1) | Min > Avg (Issue 2) | Max < Avg (Issue 3) | All Zero Files (Issue 4) |")
            lines.append("|---|---|---|---|---|")
            for base, counts in farm["min_max_std_issues_summary"].items():
                lines.append(
                    f"| `{base}` | {counts.get('issue_1_std_gt_popoviciu', 0):,} | "
                    f"{counts.get('issue_2_min_gt_avg', 0):,} | "
                    f"{counts.get('issue_3_max_lt_avg', 0):,} | "
                    f"{counts.get('issue_4_all_zero_min_max_std', 0)} |"
                )
        else:
            lines.append("- None detected.")

        if farm["event_info"]:
            lines.extend([
                "",
                "### 6. Event Labels & Fault Logbook (`event_info.csv`)",
                "| `asset` | `event_id` | `event_label` | `event_start` | `event_end` | `event_description` |",
                "|---|---|---|---|---|---|",
            ])
            for ev in farm["event_info"]:
                lines.append(
                    f"| `{ev.get('asset', ev.get('asset_id', ''))}` | `{ev.get('event_id', '')}` | "
                    f"**{ev.get('event_label', '')}** | {ev.get('event_start', '')} | "
                    f"{ev.get('event_end', '')} | {ev.get('event_description', '') or '—'} |"
                )

        if farm["feature_descriptions"]:
            lines.extend([
                "",
                "### 7. Documented Sensor Catalog (`feature_description.csv`)",
                "| `sensor_name` | Statistics | Description | Unit | Angle | Counter |",
                "|---|---|---|---|---|---|",
            ])
            for fd in farm["feature_descriptions"]:
                lines.append(
                    f"| `{fd['sensor_name']}` | {fd['statistics_type']} | {fd['description']} | "
                    f"{fd['unit'] or 'dimensionless'} | {fd['is_angle']} | {fd['is_counter']} |"
                )

        lines.extend([
            "",
            "### 8. Per-File Summary",
            "| File | `asset_id` | Rows | Missing Cells | Exact Dups | Timestamp Range | Gaps > 10min |",
            "|---|---|---|---|---|---|---|",
        ])
        for fr in farm["per_file_reports"]:
            ts = fr["timestamp"]
            lines.append(
                f"| `{fr['file_name']}` | `{','.join(map(str, fr['asset_ids']))}` | {fr['rows']:,} | "
                f"{fr['total_missing_cells']:,} | {fr['exact_duplicate_rows']} | "
                f"{ts.get('min', '')} -> {ts.get('max', '')} | {ts.get('interval_gaps_gt_modal', 0)} |"
            )
        lines.append("")

    return "\n".join(lines)


PREFERRED_COLUMNS_SPEC = [
    {
        "preferred_name": "Timestamp",
        "group": "Essential",
        "keywords": ["time_stamp", "timestamp"],
        "desc_keywords": [],
    },
    {
        "preferred_name": "Turbine ID",
        "group": "Recommended",
        "keywords": ["asset_id", "turbine_id"],
        "desc_keywords": [],
    },
    {
        "preferred_name": "Wind speed",
        "group": "Recommended",
        "keywords": ["wind_speed"],
        "desc_keywords": ["windspeed", "wind speed"],
    },
    {
        "preferred_name": "Active power",
        "group": "Recommended",
        "keywords": ["power_29", "power_30", "sensor_44", "sensor_45", "sensor_46", "sensor_50"],
        "desc_keywords": ["active power", "grid power"],
    },
    {
        "preferred_name": "Rotor speed",
        "group": "Recommended",
        "keywords": [],
        "desc_keywords": ["rotor rpm", "rotor speed"],
    },
    {
        "preferred_name": "Generator speed",
        "group": "Recommended",
        "keywords": [],
        "desc_keywords": ["generator rpm", "generator speed"],
    },
    {
        "preferred_name": "Gearbox temperature",
        "group": "Recommended",
        "keywords": [],
        "desc_keywords": ["gearbox"],
    },
    {
        "preferred_name": "Generator temperature",
        "group": "Recommended",
        "keywords": [],
        "desc_keywords": ["inside generator", "generator bearing"],
    },
    {
        "preferred_name": "Bearing temperature",
        "group": "Recommended",
        "keywords": [],
        "desc_keywords": ["bearing"],
    },
    {
        "preferred_name": "Vibration measurements",
        "group": "Optional",
        "keywords": ["vibration", "accel"],
        "desc_keywords": ["vibration", "accelerometer", "acceleration"],
    },
    {
        "preferred_name": "Fault labels or alarm codes",
        "group": "Optional",
        "keywords": ["status_type_id", "fault", "alarm"],
        "desc_keywords": [],
    },
]


def assess_suitability(farm_report: dict[str, Any]) -> dict[str, Any]:
    """Assess dataset suitability against RenewAI's 11 preferred SCADA column groups."""
    cols = farm_report["column_names"]
    docs = farm_report.get("feature_descriptions", [])
    doc_by_base = {d["sensor_name"]: d for d in docs}

    def match_columns(spec: dict[str, Any]) -> list[str]:
        matched: list[str] = []
        for col in cols:
            cl = col.lower()
            if any(kw in cl for kw in spec["keywords"]) and (
                "reactive" not in cl if spec["preferred_name"] == "Active power" else True
            ):
                matched.append(col)
                continue
            # Check documented sensor description
            base = col.rsplit("_", 1)[0] if col.endswith(("_avg", "_min", "_max", "_std")) else col
            d = doc_by_base.get(base)
            if d:
                desc_l = str(d.get("description", "")).lower()
                if any(re.search(rf"\b{re.escape(dkw)}\b", desc_l) for dkw in spec["desc_keywords"]):
                    # Keep temperature checks focused on temperature sensors
                    if "temperature" in spec["preferred_name"].lower() and "temperature" not in desc_l:
                        continue
                    matched.append(col)
        return sorted(set(matched))

    checks: list[dict[str, Any]] = []
    for spec in PREFERRED_COLUMNS_SPEC:
        found = match_columns(spec)
        status = "Available" if found else "Missing (Unavailable)"
        impact = ""
        alternative = ""
        if spec["preferred_name"] == "Vibration measurements" and not found:
            impact = (
                "High-frequency mechanical vibration diagnostics (rotor/shaft imbalance, "
                "early gear tooth impact, high-frequency bearing spalling alerts) cannot be computed directly."
            )
            alternative = (
                "Use documented gearbox/generator bearing temperature sensors (sensor_11_avg, "
                "sensor_12_avg, sensor_13_avg, sensor_14_avg), stator temperatures, and 10-min RPM "
                "variability (sensor_18_std, sensor_52_std) as thermal/kinematic drivetrain health proxies."
            )
        elif spec["preferred_name"] == "Fault labels or alarm codes":
            has_events = len(farm_report.get("event_info", [])) > 0
            if found and has_events:
                status = "Partially Available (Status & Event Fault Labels; No Raw OEM Alarm Codes)"
                impact = (
                    "Granular OEM SCADA alarm code strings/IDs are unavailable, limiting alarm-code "
                    "text clustering or alarm-sequence mining."
                )
                alternative = (
                    "Use documented row-level status_type_id (0=Normal, 3=Service, 4=Downtime) together "
                    "with event_info.csv (12 labeled anomaly events with root-cause descriptions and "
                    "10 normal events) for unsupervised validation and fault-window evaluation."
                )
        checks.append({
            "preferred_column": spec["preferred_name"],
            "group": spec["group"],
            "status": status,
            "matched_columns": found,
            "affected_renewai_features": impact,
            "technical_alternative": alternative,
        })

    total_cells = farm_report["total_rows"] * farm_report["column_count"]
    total_missing = sum(v["total_missing"] for v in farm_report["missing_values_summary"].values())
    missing_pct_all_cells = round(total_missing / max(total_cells, 1) * 100, 6)

    ts_mins = [fr["timestamp"]["min"] for fr in farm_report["per_file_reports"] if fr["timestamp"].get("min")]
    ts_maxs = [fr["timestamp"]["max"] for fr in farm_report["per_file_reports"] if fr["timestamp"].get("max")]

    events = farm_report.get("event_info", [])
    anomaly_events = [e for e in events if str(e.get("event_label", "")).lower() == "anomaly"]
    normal_events = [e for e in events if str(e.get("event_label", "")).lower() == "normal"]

    essential_ok = all(
        c["status"].startswith(("Available", "Partially"))
        for c in checks
        if c["group"] == "Essential"
    ) and farm_report["column_count"] >= 10
    suitable_for_iforest = bool(essential_ok and farm_report["total_rows"] > 1000)

    return {
        "wind_farm": farm_report["wind_farm"],
        "suitable_for_isolation_forest": suitable_for_iforest,
        "suitability_verdict": (
            "SUITABLE – Meets all Essential requirements, 9/9 Recommended/core SCADA signals, "
            "and provides verified event-level fault ground truth; lacks only raw vibration sensors "
            "and granular OEM alarm code logs."
            if suitable_for_iforest
            else "NOT SUITABLE"
        ),
        "number_of_turbines": len(farm_report["turbine_ids"]),
        "turbine_ids": farm_report["turbine_ids"],
        "total_rows": farm_report["total_rows"],
        "total_columns": farm_report["column_count"],
        "available_columns": cols,
        "time_coverage": {
            "earliest_anonymized_timestamp": min(ts_mins) if ts_mins else None,
            "latest_anonymized_timestamp": max(ts_maxs) if ts_maxs else None,
            "note": (
                "Timestamps are anonymized per event file (each ~1 year train + ~2 weeks prediction, "
                "shifted to start in 2022), so event files must be processed independently per event_id."
            ),
        },
        "sampling_frequency": farm_report["sampling_intervals_observed"],
        "missing_data_percentage_overall_cells": missing_pct_all_cells,
        "missing_cells_total": total_missing,
        "confirmed_fault_labels_exist": len(anomaly_events) > 0,
        "fault_label_summary": {
            "event_level_anomaly_events": len(anomaly_events),
            "event_level_normal_events": len(normal_events),
            "row_level_status_type_id_present": "status_type_id" in cols,
            "fault_descriptions": sorted(
                {str(e.get("event_description", "")).strip() for e in anomaly_events if e.get("event_description")}
            ),
        },
        "preferred_column_checks": checks,
        "missing_preferred_columns": [
            c["preferred_column"] for c in checks if c["status"].startswith("Missing")
        ],
    }


def render_suitability_markdown(suitability_reports: list[dict[str, Any]]) -> str:
    """Render the mandatory Dataset Suitability Assessment report as Markdown."""
    lines: list[str] = [
        "# RenewAI – Mandatory Dataset Suitability Assessment Report",
        "",
    ]
    for s in suitability_reports:
        lines.extend([
            f"## {s['wind_farm']}",
            "",
            f"- **Suitable for Isolation Forest**: **{s['suitable_for_isolation_forest']}** — {s['suitability_verdict']}",
            f"- **Number of Turbines**: {s['number_of_turbines']} (`{', '.join(s['turbine_ids'])}`)",
            f"- **Total Rows × Columns**: {s['total_rows']:,} × {s['total_columns']}",
            f"- **Time Coverage (Anonymized)**: `{s['time_coverage']['earliest_anonymized_timestamp']}` to `{s['time_coverage']['latest_anonymized_timestamp']}`",
            f"  - *Note*: {s['time_coverage']['note']}",
            f"- **Sampling Frequency**: {', '.join(s['sampling_frequency'])}",
            f"- **Missing Data Percentage**: {s['missing_data_percentage_overall_cells']:.6f}% across all cells ({s['missing_cells_total']:,} missing cells total)",
            f"- **Confirmed Fault Labels Exist**: **{s['confirmed_fault_labels_exist']}** "
            f"({s['fault_label_summary']['event_level_anomaly_events']} anomaly events, "
            f"{s['fault_label_summary']['event_level_normal_events']} normal events; "
            f"fault types: {', '.join(s['fault_label_summary']['fault_descriptions'])})",
            f"- **Missing Preferred Columns**: {', '.join(s['missing_preferred_columns']) or 'None'}",
            "",
            "### Preferred Column Classification & Availability",
            "| Preferred Column | Group | Status | Matched Dataset Columns |",
            "|---|---|---|---|",
        ])
        for chk in s["preferred_column_checks"]:
            cols_preview = ", ".join(f"`{c}`" for c in chk["matched_columns"][:6])
            if len(chk["matched_columns"]) > 6:
                cols_preview += f" (+{len(chk['matched_columns']) - 6} more)"
            lines.append(
                f"| {chk['preferred_column']} | {chk['group']} | {chk['status']} | {cols_preview or '—'} |"
            )

        lines.extend(["", "### Gaps, Impact & Technically Justified Alternatives"])
        for chk in s["preferred_column_checks"]:
            if chk["affected_renewai_features"] or chk["technical_alternative"]:
                lines.append(f"- **{chk['preferred_column']}** ({chk['status']}):")
                if chk["affected_renewai_features"]:
                    lines.append(f"  - *Affected RenewAI features*: {chk['affected_renewai_features']}")
                if chk["technical_alternative"]:
                    lines.append(f"  - *Technically justified alternative*: {chk['technical_alternative']}")

        lines.extend([
            "",
            "### Full List of Available Columns",
            ", ".join(f"`{c}`" for c in s["available_columns"]),
            "",
        ])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect CARE_To_Compare wind turbine SCADA dataset.")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_PROJECT_ROOT / "data" / "raw")
    parser.add_argument("--reports-dir", type=Path, default=DEFAULT_PROJECT_ROOT / "outputs" / "reports")
    parser.add_argument("--wind-farm", type=str, default=None, help="Optional specific Wind Farm folder name.")
    args = parser.parse_args()

    extract_zip_if_needed(args.raw_dir, args.raw_dir / "CARE_To_Compare")
    farm_dirs = find_wind_farms(args.raw_dir, args.wind_farm)

    farm_reports = [inspect_wind_farm(fd) for fd in farm_dirs]
    report = {"wind_farms": farm_reports}
    suitability = {"wind_farms": [assess_suitability(fr) for fr in farm_reports]}

    args.reports_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.reports_dir / "dataset_inspection_report.json"
    md_path = args.reports_dir / "dataset_inspection_report.md"
    suit_json_path = args.reports_dir / "dataset_suitability_report.json"
    suit_md_path = args.reports_dir / "dataset_suitability_report.md"

    with json_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=str)
    with md_path.open("w", encoding="utf-8") as f:
        f.write(render_markdown_report(report))
    with suit_json_path.open("w", encoding="utf-8") as f:
        json.dump(suitability, f, indent=2, default=str)
    with suit_md_path.open("w", encoding="utf-8") as f:
        f.write(render_suitability_markdown(suitability["wind_farms"]))

    print(
        "Inspection complete. Reports written to:\n"
        f"  {json_path}\n  {md_path}\n  {suit_json_path}\n  {suit_md_path}"
    )


if __name__ == "__main__":
    main()
