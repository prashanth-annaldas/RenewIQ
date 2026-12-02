"""Phase 2: Wind Turbine SCADA Data Cleaning Module.

Loads raw SCADA event CSVs for a wind farm, enriches them with event metadata
without modifying raw files, removes exact duplicates, parses and validates
timestamps, sorts chronologically per (asset_id, event_id), handles infinite
values, interpolates only small gaps in continuous sensors, flags documented
physical/statistical plausibility violations without deleting potential
anomalies, drops documented contaminated/constant columns, and saves a full
cleaning audit log alongside the cleaned dataset.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from inspect_dataset import (
    DEFAULT_PROJECT_ROOT,
    find_wind_farms,
    load_event_info,
    load_feature_descriptions,
    read_csv_auto,
)

# Sensors whose Min/Max/Std have severe scaling mismatch in Wind Farm A
# (sensor_31_avg is scaled ~[-0.08, 0.25] while min/max/std are unscaled ~[-1003, 1003]).
DEFAULT_CONTAMINATED_DROP_COLS = [
    "sensor_31_min",
    "sensor_31_max",
    "sensor_31_std",
]


def _build_physical_bounds(
    feature_desc: pd.DataFrame | None, columns: list[str]
) -> dict[str, tuple[float | None, float | None]]:
    """Derive conservative physical plausibility bounds from documented units."""
    bounds: dict[str, tuple[float | None, float | None]] = {}
    if feature_desc is None:
        return bounds

    desc_map = feature_desc.set_index("sensor_name").to_dict(orient="index")
    for col in columns:
        base = col.rsplit("_", 1)[0] if col.endswith(("_avg", "_min", "_max", "_std")) else col
        info = desc_map.get(base)
        if not info or col.endswith("_std"):
            continue
        unit = str(info.get("unit", "")).strip()
        desc = str(info.get("description", "")).lower()

        if "windspeed" in desc or unit == "m/s":
            bounds[col] = (0.0, 60.0)
        elif unit.endswith("C") or "temperature" in desc:
            bounds[col] = (-40.0, 150.0)
        elif unit == "rpm":
            bounds[col] = (0.0, 5000.0)
        elif unit == "Hz":
            bounds[col] = (40.0, 65.0)
        elif "relative direction" in desc:
            bounds[col] = (-180.0, 180.0)
        elif "absolute direction" in desc or "nacelle direction" in desc:
            bounds[col] = (0.0, 360.0)
        elif "pitch angle" in desc:
            bounds[col] = (-20.0, 120.0)
    return bounds


def clean_wind_farm(
    raw_dir: Path,
    processed_dir: Path,
    reports_dir: Path,
    wind_farm: str = "Wind Farm A",
    max_interp_gap: int = 3,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run Phase 2 data cleaning independently across all event files in a wind farm."""
    farm_dirs = find_wind_farms(raw_dir, target_farm=wind_farm)
    farm_dir = farm_dirs[0]
    datasets_dir = farm_dir / "datasets"
    csv_files = sorted(datasets_dir.glob("*.csv"), key=lambda p: (len(p.stem), p.stem))

    event_info = load_event_info(farm_dir)
    feature_desc = load_feature_descriptions(farm_dir)

    event_meta_map: dict[int, dict[str, Any]] = {}
    if event_info is not None:
        for rec in event_info.fillna("").to_dict(orient="records"):
            eid = int(rec["event_id"])
            event_meta_map[eid] = rec

    cleaned_frames: list[pd.DataFrame] = []
    audit: dict[str, Any] = {
        "wind_farm": wind_farm,
        "files_processed": len(csv_files),
        "max_interpolation_gap_steps": max_interp_gap,
        "rows_raw_total": 0,
        "rows_removed_exact_duplicates": 0,
        "rows_removed_invalid_timestamps": 0,
        "rows_retained_total": 0,
        "infinite_values_replaced_with_nan": 0,
        "missing_cells_before_interpolation": 0,
        "missing_cells_interpolated": 0,
        "missing_cells_remaining_after_interpolation": 0,
        "dropped_columns": {},
        "physical_limit_flags_counts": {},
        "per_file_audit": [],
    }

    # Discover columns constant across ALL files in the farm before dropping
    all_raw_dfs: list[tuple[Path, pd.DataFrame]] = []
    for csv_path in csv_files:
        df = read_csv_auto(csv_path)
        all_raw_dfs.append((csv_path, df))

    common_cols = list(all_raw_dfs[0][1].columns)
    sensor_cols_all = [
        c for c in common_cols if c not in {"time_stamp", "asset_id", "id", "train_test", "status_type_id"}
    ]
    constant_across_farm = [
        c
        for c in sensor_cols_all
        if all(df[c].nunique(dropna=True) <= 1 for _, df in all_raw_dfs if c in df.columns)
    ]

    drop_cols_reason: dict[str, str] = {}
    for c in DEFAULT_CONTAMINATED_DROP_COLS:
        if c in common_cols:
            drop_cols_reason[c] = "Documented unscaled kVAr mismatch vs normalized sensor_31_avg"
    for c in constant_across_farm:
        drop_cols_reason[c] = "Zero-variance constant column across all files in wind farm"
    audit["dropped_columns"] = drop_cols_reason

    physical_bounds = _build_physical_bounds(feature_desc, common_cols)
    physical_flag_totals: dict[str, int] = {}

    for csv_path, df in all_raw_dfs:
        event_id = int(csv_path.stem)
        n_raw = len(df)
        audit["rows_raw_total"] += n_raw

        # 1. Remove exact duplicates
        n_before_dup = len(df)
        df = df.drop_duplicates().copy()
        n_dup_removed = n_before_dup - len(df)
        audit["rows_removed_exact_duplicates"] += n_dup_removed

        # 2. Parse timestamps and remove invalid timestamps
        df["time_stamp"] = pd.to_datetime(df["time_stamp"], errors="coerce")
        n_invalid_ts = int(df["time_stamp"].isna().sum())
        if n_invalid_ts > 0:
            df = df.dropna(subset=["time_stamp"]).copy()
        audit["rows_removed_invalid_timestamps"] += n_invalid_ts

        # Attach event metadata (without leaking future test labels into features)
        ev_meta = event_meta_map.get(event_id, {})
        df["event_id"] = event_id
        df["event_label"] = str(ev_meta.get("event_label", "unknown"))
        raw_desc = str(ev_meta.get("event_description", "")).strip()
        df["event_description"] = raw_desc if raw_desc and raw_desc.lower() != "nan" else "normal_operation"

        ev_start = pd.to_datetime(ev_meta.get("event_start"), errors="coerce")
        ev_end = pd.to_datetime(ev_meta.get("event_end"), errors="coerce")
        if pd.notna(ev_start) and pd.notna(ev_end):
            df["in_event_window"] = (
                (df["time_stamp"] >= ev_start) & (df["time_stamp"] <= ev_end)
            ).astype(np.int8)
        else:
            df["in_event_window"] = np.int8(0)

        # 3. Sort chronologically per turbine (within this independent event timeline)
        df = df.sort_values(["asset_id", "time_stamp", "id"]).reset_index(drop=True)

        # 4. Drop documented contaminated & farm-wide constant columns
        cols_to_drop = [c for c in drop_cols_reason if c in df.columns]
        if cols_to_drop:
            df = df.drop(columns=cols_to_drop)

        # 5. Replace +/-inf with NaN on numeric sensor columns
        meta_cols = {
            "time_stamp",
            "asset_id",
            "id",
            "train_test",
            "status_type_id",
            "event_id",
            "event_label",
            "event_description",
            "in_event_window",
        }
        continuous_cols = [
            c for c in df.columns if c not in meta_cols and pd.api.types.is_numeric_dtype(df[c])
        ]

        inf_count = 0
        for col in continuous_cols:
            is_inf = np.isinf(df[col].to_numpy(dtype=np.float64, na_value=np.nan))
            cnt = int(is_inf.sum())
            if cnt > 0:
                inf_count += cnt
                df.loc[is_inf, col] = np.nan
        audit["infinite_values_replaced_with_nan"] += inf_count

        # 6. Interpolate ONLY small gaps per turbine within this event
        missing_before = int(df[continuous_cols].isna().sum().sum())
        audit["missing_cells_before_interpolation"] += missing_before

        if missing_before > 0:
            for col in continuous_cols:
                if df[col].isna().any():
                    df[col] = df.groupby("asset_id", group_keys=False)[col].apply(
                        lambda s: s.interpolate(method="linear", limit=max_interp_gap, limit_area="inside")
                    )

        missing_after = int(df[continuous_cols].isna().sum().sum())
        interpolated_cells = missing_before - missing_after
        audit["missing_cells_interpolated"] += interpolated_cells
        audit["missing_cells_remaining_after_interpolation"] += missing_after

        # 7. Flag out-of-physical-range readings WITHOUT deleting extreme values
        #    (e.g. 205°C spikes may represent real overheating or sensor fault anomalies)
        any_flag = np.zeros(len(df), dtype=bool)
        file_flag_details: dict[str, int] = {}
        for col in continuous_cols:
            if col not in physical_bounds:
                continue
            low, high = physical_bounds[col]
            out_mask = np.zeros(len(df), dtype=bool)
            if low is not None:
                out_mask |= df[col].to_numpy() < low
            if high is not None:
                out_mask |= df[col].to_numpy() > high
            cnt = int(out_mask.sum())
            if cnt > 0:
                any_flag |= out_mask
                file_flag_details[col] = cnt
                physical_flag_totals[col] = physical_flag_totals.get(col, 0) + cnt
        df["has_extreme_physical_flag"] = any_flag.astype(np.int8)

        audit["rows_retained_total"] += len(df)
        audit["per_file_audit"].append({
            "file_name": csv_path.name,
            "event_id": event_id,
            "asset_ids": sorted(df["asset_id"].unique().tolist()),
            "rows_raw": n_raw,
            "rows_retained": len(df),
            "exact_duplicates_removed": n_dup_removed,
            "invalid_timestamps_removed": n_invalid_ts,
            "inf_replaced": inf_count,
            "missing_before_interp": missing_before,
            "missing_interpolated": interpolated_cells,
            "missing_remaining": missing_after,
            "extreme_physical_flag_rows": int(any_flag.sum()),
            "extreme_physical_flag_columns": file_flag_details,
        })
        cleaned_frames.append(df)

    audit["physical_limit_flags_counts"] = dict(
        sorted(physical_flag_totals.items(), key=lambda kv: kv[1], reverse=True)
    )

    cleaned_df = pd.concat(cleaned_frames, ignore_index=True)
    cleaned_df = cleaned_df.sort_values(["asset_id", "event_id", "time_stamp", "id"]).reset_index(drop=True)

    processed_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    cleaned_csv_path = processed_dir / "cleaned_scada.csv"
    cleaned_df.to_csv(cleaned_csv_path, index=False)

    summary_path = reports_dir / "cleaning_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2, default=str)

    print(
        f"Cleaning complete: {audit['rows_retained_total']:,} rows retained "
        f"({audit['rows_removed_exact_duplicates']} duplicates removed, "
        f"{audit['missing_cells_interpolated']} missing cells interpolated, "
        f"{len(audit['dropped_columns'])} columns dropped)."
    )
    print(f"Saved cleaned dataset to {cleaned_csv_path}")
    print(f"Saved cleaning audit to {summary_path}")
    return cleaned_df, audit


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean CARE_To_Compare SCADA data.")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_PROJECT_ROOT / "data" / "raw")
    parser.add_argument("--processed-dir", type=Path, default=DEFAULT_PROJECT_ROOT / "data" / "processed")
    parser.add_argument("--reports-dir", type=Path, default=DEFAULT_PROJECT_ROOT / "outputs" / "reports")
    parser.add_argument("--wind-farm", type=str, default="Wind Farm A")
    parser.add_argument("--max-interp-gap", type=int, default=3)
    args = parser.parse_args()

    clean_wind_farm(
        raw_dir=args.raw_dir,
        processed_dir=args.processed_dir,
        reports_dir=args.reports_dir,
        wind_farm=args.wind_farm,
        max_interp_gap=args.max_interp_gap,
    )


if __name__ == "__main__":
    main()
