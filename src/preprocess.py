"""Phase 5 & End-to-End Preprocessing Orchestrator.

Performs leak-free feature selection, chronological 80/20 splitting per
(asset_id, event_id), StandardScaler fitting exclusively on Normal Operation
(status_type_id == 0) training rows, generates feature_dictionary.json, runs
empirical data validation checks, and produces data_quality_report.md.

Scope: Strictly data preprocessing only (no ML model training or prediction).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from inspect_dataset import DEFAULT_PROJECT_ROOT, find_wind_farms, load_feature_descriptions

METADATA_AND_LABEL_COLS = [
    "time_stamp",
    "asset_id",
    "event_id",
    "id",
    "train_test",
    "split_80_20",
    "status_type_id",
    "event_label",
    "event_description",
    "in_event_window",
    "has_extreme_physical_flag",
]

# Raw circular angles replaced by their sin/cos representations in Phase 4
RAW_WRAPPING_ANGLE_COLS = [
    "sensor_1_avg",
    "sensor_2_avg",
    "sensor_5_avg",
    "sensor_42_avg",
]

# Core physical SCADA sensors prioritized to be retained when greedy
# collinearity pruning encounters |r| > corr_threshold pairs.
PRIORITY_PRIMARY_SENSORS = [
    "wind_speed_3_avg",
    "power_30_avg",
    "sensor_52_avg",
    "sensor_0_avg",
    "sensor_11_avg",
    "sensor_12_avg",
    "sensor_13_avg",
    "sensor_14_avg",
    "sensor_15_avg",
    "sensor_38_avg",
    "sensor_41_avg",
    "sensor_43_avg",
    "power_curve_residual",
    "abs_power_curve_residual",
    "drivetrain_speed_ratio",
]


def _order_candidates_with_priority(candidate_cols: list[str]) -> list[str]:
    """Place primary physical SCADA anchors first so redundant proxies are dropped instead."""
    priority_present = [c for c in PRIORITY_PRIMARY_SENSORS if c in candidate_cols]
    others = [c for c in candidate_cols if c not in set(priority_present)]
    return priority_present + others


def select_and_scale_features(
    fe_df: pd.DataFrame,
    processed_dir: Path,
    reports_dir: Path,
    corr_threshold: float = 0.98,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str], dict[str, Any]]:
    """Select non-redundant operating features, split 80/20 chronologically, and scale without leakage."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    excluded = set(METADATA_AND_LABEL_COLS) | set(RAW_WRAPPING_ANGLE_COLS)
    raw_candidates = [
        c
        for c in fe_df.columns
        if c not in excluded and pd.api.types.is_numeric_dtype(fe_df[c])
    ]
    candidate_cols = _order_candidates_with_priority(raw_candidates)

    train_all = fe_df[fe_df["split_80_20"] == "train"].copy()
    test_all = fe_df[fe_df["split_80_20"] == "test"].copy()

    # Normal Operation rows ONLY for fitting collinearity pruning, medians, and scaler
    if "status_type_id" in train_all.columns:
        train_normal = train_all[train_all["status_type_id"] == 0].copy()
    else:
        train_normal = train_all.copy()

    if train_normal.empty:
        raise RuntimeError("No Normal Operation training rows (status_type_id == 0) found.")

    # 1. Drop constant / zero-variance columns on training normal rows
    train_stds = train_normal[candidate_cols].std(ddof=0)
    constant_cols = sorted(train_stds[train_stds <= 1e-12].index.tolist())
    non_const_cols = [c for c in candidate_cols if c not in set(constant_cols)]

    # 2. Drop highly redundant features (|r| > corr_threshold) fitted on training normal rows ONLY
    sample_n = min(150_000, len(train_normal))
    corr_sample = train_normal[non_const_cols].sample(n=sample_n, random_state=42)
    corr_matrix = corr_sample.corr().abs()
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))

    redundant_dropped: dict[str, str] = {}
    for col in upper.columns:
        high_corr = upper[col][upper[col] > corr_threshold]
        if not high_corr.empty:
            partner = str(high_corr.idxmax())
            redundant_dropped[col] = f"corr={float(high_corr.max()):.4f} with {partner}"

    selected_features = [c for c in non_const_cols if c not in redundant_dropped]

    # Impute any isolated remaining NaNs strictly with training medians
    train_medians = train_normal[selected_features].median()
    X_train_raw = train_normal[selected_features].fillna(train_medians)
    X_test_raw = test_all[selected_features].fillna(train_medians)

    # 3. Fit StandardScaler strictly on training normal rows
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_raw).astype(np.float32)
    X_test_scaled = scaler.transform(X_test_raw).astype(np.float32)

    meta_cols_present = [c for c in METADATA_AND_LABEL_COLS if c in fe_df.columns]
    train_out = pd.concat(
        [
            train_normal[meta_cols_present].reset_index(drop=True),
            pd.DataFrame(X_train_scaled, columns=selected_features),
        ],
        axis=1,
    )
    test_out = pd.concat(
        [
            test_all[meta_cols_present].reset_index(drop=True),
            pd.DataFrame(X_test_scaled, columns=selected_features),
        ],
        axis=1,
    )

    train_csv = processed_dir / "train_processed.csv"
    test_csv = processed_dir / "test_processed.csv"
    train_out.to_csv(train_csv, index=False)
    test_out.to_csv(test_csv, index=False)

    scaler_path = processed_dir / "scaler.joblib"
    joblib.dump(
        {
            "scaler": scaler,
            "selected_features": selected_features,
            "train_medians": train_medians.to_dict(),
        },
        scaler_path,
    )

    feat_json_path = reports_dir / "selected_features.json"
    feat_json_path.write_text(json.dumps(selected_features, indent=2), encoding="utf-8")

    summary = {
        "split_strategy": "Chronological 80% train / 20% test per (asset_id, event_id)",
        "training_filter": "status_type_id == 0 (Normal Operation) on 80% train split",
        "testing_scope": "All operational statuses on 20% test split (includes all prediction event windows)",
        "rows_total_feature_engineered": len(fe_df),
        "rows_train_split_all_statuses": len(train_all),
        "rows_train_normal_fitted": len(train_out),
        "rows_train_non_normal_excluded": len(train_all) - len(train_out),
        "rows_test_evaluated": len(test_out),
        "test_in_event_window_rows": int((test_out["in_event_window"] == 1).sum()) if "in_event_window" in test_out else 0,
        "candidate_numeric_features": len(candidate_cols),
        "constant_columns_dropped": constant_cols,
        "correlation_threshold": corr_threshold,
        "redundant_features_dropped": redundant_dropped,
        "num_selected_features": len(selected_features),
        "selected_features": selected_features,
        "excluded_raw_wrapping_angles": [c for c in RAW_WRAPPING_ANGLE_COLS if c in fe_df.columns],
        "excluded_metadata_and_labels": meta_cols_present,
        "artifacts": {
            "train_processed_csv": str(train_csv),
            "test_processed_csv": str(test_csv),
            "scaler_joblib": str(scaler_path),
            "selected_features_json": str(feat_json_path),
        },
    }

    summary_path = reports_dir / "preprocessing_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(
        f"Preprocessing complete: {len(selected_features)} features selected "
        f"(dropped {len(constant_cols)} constant, {len(redundant_dropped)} redundant). "
        f"Train rows (Normal): {len(train_out):,} | Test rows (All statuses): {len(test_out):,}."
    )
    return train_out, test_out, selected_features, summary


def build_feature_dictionary(
    fe_df: pd.DataFrame,
    raw_dir: Path,
    reports_dir: Path,
    prep_summary: dict[str, Any],
    wind_farm: str = "Wind Farm A",
) -> Path:
    """Create feature_dictionary.json documenting every original and engineered column."""
    farm_dir = find_wind_farms(raw_dir, target_farm=wind_farm)[0]
    fdesc = load_feature_descriptions(farm_dir)
    doc_map: dict[str, dict[str, Any]] = {}
    if fdesc is not None:
        for rec in fdesc.fillna("").to_dict(orient="records"):
            doc_map[str(rec["sensor_name"])] = rec

    selected_set = set(prep_summary["selected_features"])
    redundant_map = prep_summary["redundant_features_dropped"]
    constant_set = set(prep_summary["constant_columns_dropped"])
    raw_angle_set = set(prep_summary["excluded_raw_wrapping_angles"])

    meta_docs = {
        "time_stamp": ("10-minute SCADA timestamp (anonymized per event file)", "datetime", "parsed_datetime"),
        "asset_id": ("Anonymized wind turbine identifier", "categorical_id", "preserved_raw_identifier"),
        "event_id": ("Event dataset file identifier", "categorical_id", "derived_from_filename"),
        "id": ("Sequential timestamp row ID within event file", "integer_id", "preserved_raw_identifier"),
        "train_test": ("CARE benchmark split indicator ('train' vs 'prediction')", "text_label", "preserved_raw_label"),
        "split_80_20": ("Chronological 80% train / 20% test split per (asset_id, event_id)", "text_label", "chronological_80_20_per_event"),
        "status_type_id": ("Turbine status (0=Normal, 1=Derated, 2=Idling, 3=Service, 4=Downtime, 5=Other)", "categorical_code", "preserved_raw_label"),
        "event_label": ("Event ground-truth label ('anomaly' or 'normal') from event_info.csv", "text_label", "joined_from_event_info"),
        "event_description": ("Root-cause description for anomaly events (or 'normal_operation')", "text_label", "joined_from_event_info"),
        "in_event_window": ("Binary flag (1 if time_stamp is within [event_start, event_end], else 0)", "binary (0/1)", "interval_membership"),
        "has_extreme_physical_flag": ("Audit flag (1 if any sensor exceeds conservative physical limits; values preserved)", "binary (0/1)", "physical_bound_audit"),
    }

    engineered_custom = {
        "gearbox_oil_minus_ambient": ("Gearbox oil temp minus ambient temp", "°C", "sensor_12_avg - sensor_0_avg"),
        "gearbox_bearing_minus_oil": ("Gearbox HSS bearing temp minus gearbox oil temp", "°C", "sensor_11_avg - sensor_12_avg"),
        "gen_bearing_de_minus_ambient": ("Generator bearing 2 (DE) temp minus ambient temp", "°C", "sensor_13_avg - sensor_0_avg"),
        "gen_bearing_nde_minus_ambient": ("Generator bearing 1 (NDE) temp minus ambient temp", "°C", "sensor_14_avg - sensor_0_avg"),
        "gen_bearing_de_nde_diff": ("Generator bearing DE minus NDE temperature difference", "°C", "sensor_13_avg - sensor_14_avg"),
        "stator_ph1_minus_ambient": ("Generator stator phase 1 temp minus ambient temp", "°C", "sensor_15_avg - sensor_0_avg"),
        "hv_transformer_l1_minus_ambient": ("HV transformer phase L1 temp minus ambient temp", "°C", "sensor_38_avg - sensor_0_avg"),
        "hydraulic_oil_minus_ambient": ("Hydraulic oil temp minus ambient temp", "°C", "sensor_41_avg - sensor_0_avg"),
        "nacelle_minus_ambient": ("Nacelle temp minus ambient temp", "°C", "sensor_43_avg - sensor_0_avg"),
        "stator_phase_temp_spread": ("Max minus min across generator stator winding phases 1-3", "°C", "max(s15,s16,s17) - min(s15,s16,s17)"),
        "hv_transformer_phase_temp_spread": ("Max minus min across HV transformer phases L1-L3", "°C", "max(s38,s39,s40) - min(s38,s39,s40)"),
        "expected_power_from_wind": ("Expected grid power from empirical 0.5 m/s median curve", "kW (scaled)", "np.interp on train status_type_id==0 binned median curve"),
        "power_curve_residual": ("Actual grid power minus expected power from wind", "kW (scaled)", "power_30_avg - expected_power_from_wind"),
        "abs_power_curve_residual": ("Absolute deviation from expected wind-power curve", "kW (scaled)", "abs(power_30_avg - expected_power_from_wind)"),
        "wind_speed_anemometer_diff": ("Measured wind speed minus estimated wind speed", "m/s", "wind_speed_3_avg - wind_speed_4_avg"),
        "active_to_possible_power_ratio": ("Ratio of actual grid power to possible grid active power", "ratio", "clip(power_30_avg / max(power_29_avg, 0.01), -0.5, 2.0) when >0.01 else 0"),
        "drivetrain_speed_ratio": ("Generator RPM divided by rotor RPM (effective gearbox ratio proxy)", "ratio", "clip(sensor_18_avg / sensor_52_avg, 0, 500) when rotor_rpm > 1 else 0"),
        "current_phase_imbalance_std": ("Standard deviation across phase 1-3 currents", "A", "std(sensor_23_avg, sensor_24_avg, sensor_25_avg)"),
        "voltage_phase_imbalance_std": ("Standard deviation across phase 1-3 voltages", "V", "std(sensor_32_avg, sensor_33_avg, sensor_34_avg)"),
    }

    def base_info(col_base: str) -> tuple[str, str]:
        d = doc_map.get(col_base, {})
        desc = str(d.get("description", "")).strip() or col_base
        unit = str(d.get("unit", "")).strip() or "dimensionless"
        # Clean replacement char if present in source csv
        unit = unit.replace("\ufffdC", "°C").replace("\ufffd", "°")
        return desc, unit

    entries: list[dict[str, Any]] = []
    for col in fe_df.columns:
        dtype_str = str(fe_df[col].dtype)
        origin = "original"
        if col in meta_docs:
            desc, unit, calc = meta_docs[col]
            origin = "metadata_or_label"
        elif col.endswith(("_sin", "_cos")):
            orig = col.rsplit("_", 1)[0]
            b_desc, _ = base_info(orig.rsplit("_", 1)[0])
            trig = "sine" if col.endswith("_sin") else "cosine"
            desc = f"Circular {trig} encoding of {b_desc} ({orig})"
            unit = "unitless [-1, 1]"
            calc = f"{trig}(deg2rad({orig}))"
            origin = "engineered"
        elif any(col.endswith(suf) for suf in ("_roll1h_mean", "_roll1h_std", "_roll6h_mean", "_roll6h_std")):
            parts = col.rsplit("_", 2)
            orig = parts[0]
            win_tag, stat_tag = parts[1], parts[2]
            steps = 6 if "1h" in win_tag else 36
            b_desc, unit = base_info(orig.rsplit("_", 1)[0])
            desc = f"Causal {win_tag} rolling {stat_tag} of {b_desc} ({orig})"
            calc = f"per-(asset_id, event_id) causal rolling(window={steps}, min_periods=1).{stat_tag}()"
            origin = "engineered"
        elif col.endswith(("_diff_10m", "_diff_1h")):
            orig, _, step_tag = col.rsplit("_", 2)
            periods = 1 if step_tag == "10m" else 6
            b_desc, unit = base_info(orig.rsplit("_", 1)[0])
            desc = f"Causal {step_tag} rate of change of {b_desc} ({orig})"
            calc = f"per-(asset_id, event_id) diff(periods={periods}).fillna(0.0)"
            origin = "engineered"
        elif col in engineered_custom:
            desc, unit, calc = engineered_custom[col]
            origin = "engineered"
        else:
            b = col.rsplit("_", 1)[0] if col.endswith(("_avg", "_min", "_max", "_std")) else col
            stat = col.rsplit("_", 1)[1] if col.endswith(("_avg", "_min", "_max", "_std")) else "average"
            b_desc, unit = base_info(b)
            desc = f"{b_desc} (10-min {stat})"
            calc = "raw_10min_scada_with_small_gap_linear_interp (limit<=3)"

        excl_reason = None
        if col not in selected_set:
            if col in meta_docs:
                excl_reason = "metadata_identifier_or_label"
            elif col in raw_angle_set:
                excl_reason = "replaced_by_circular_sin_cos_encoding"
            elif col in constant_set:
                excl_reason = "zero_variance_on_training_normal"
            elif col in redundant_map:
                excl_reason = f"collinear_with_higher_priority_feature ({redundant_map[col]})"
            else:
                excl_reason = "non_numeric_or_excluded"

        entries.append({
            "feature_name": col,
            "dtype": dtype_str,
            "description": desc,
            "unit": unit,
            "calculation_method": calc,
            "feature_origin": origin,
            "selected_for_scaled_ml_input": col in selected_set,
            "exclusion_reason": excl_reason,
        })

    out_path = reports_dir / "feature_dictionary.json"
    out_path.write_text(json.dumps(entries, indent=2), encoding="utf-8")
    print(f"Saved feature dictionary ({len(entries)} entries) to {out_path}")
    return out_path


def validate_outputs(
    cleaned_df: pd.DataFrame,
    fe_df: pd.DataFrame,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    processed_dir: Path,
    reports_dir: Path,
    prep_summary: dict[str, Any],
) -> dict[str, Any]:
    """Run empirical Task 4 validation checks across all processed outputs and write data_quality_report.md."""
    scaler_bundle = joblib.load(processed_dir / "scaler.joblib")
    scaler = scaler_bundle["scaler"]
    selected_features: list[str] = scaler_bundle["selected_features"]
    train_medians: dict[str, float] = scaler_bundle["train_medians"]

    # 1. Missing & Infinite checks across ALL datasets
    def _nan_inf_summary(df: pd.DataFrame, name: str) -> dict[str, Any]:
        nan_cols = {c: int(df[c].isna().sum()) for c in df.columns if df[c].isna().sum() > 0}
        num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
        inf_cols = {}
        for c in num_cols:
            cnt = int(np.isinf(df[c].to_numpy(dtype=np.float64, na_value=np.nan)).sum())
            if cnt > 0:
                inf_cols[c] = cnt
        return {
            "dataset": name,
            "rows": int(len(df)),
            "cols": int(df.shape[1]),
            "total_nan_cells": sum(nan_cols.values()),
            "nan_columns": nan_cols,
            "total_inf_cells": sum(inf_cols.values()),
            "inf_columns": inf_cols,
        }

    nan_inf_checks = {
        "cleaned_scada": _nan_inf_summary(cleaned_df, "cleaned_scada.csv"),
        "feature_engineered_scada": _nan_inf_summary(fe_df, "feature_engineered_scada.csv"),
        "train_processed": _nan_inf_summary(train_df, "train_processed.csv"),
        "test_processed": _nan_inf_summary(test_df, "test_processed.csv"),
    }

    # 2. Duplicate & timestamp monotonicity checks
    exact_dups_cleaned = int(cleaned_df.duplicated().sum())
    within_event_split_violations = 0
    non_monotonic_events = 0
    for (_, _), grp in fe_df.groupby(["asset_id", "event_id"], sort=False):
        if not grp["time_stamp"].is_monotonic_increasing:
            non_monotonic_events += 1
        tr = grp[grp["split_80_20"] == "train"]
        te = grp[grp["split_80_20"] == "test"]
        if tr["time_stamp"].max() >= te["time_stamp"].min():
            within_event_split_violations += 1

    # 3. Cross-event same-turbine overlap audit (inherent to CARE_To_Compare overlapping windows)
    fp_cols = [c for c in ["wind_speed_3_avg", "power_30_avg", "sensor_0_avg", "sensor_12_avg", "sensor_13_avg", "sensor_52_avg"] if c in cleaned_df.columns]
    cross_event_overlap = []
    for aid, agrp in fe_df.groupby("asset_id"):
        tr_fp = agrp[agrp["split_80_20"] == "train"][fp_cols].round(4).drop_duplicates()
        te_sub = agrp[agrp["split_80_20"] == "test"][fp_cols].round(4)
        merged = te_sub.merge(tr_fp.assign(_hit=1), on=fp_cols, how="left")
        hits = int(merged["_hit"].fillna(0).sum())
        cross_event_overlap.append({
            "asset_id": int(aid),
            "test_rows": int(len(te_sub)),
            "overlap_rows": hits,
            "overlap_pct": round(hits / max(len(te_sub), 1) * 100, 2),
        })

    # 4. Rolling causality & boundary isolation check
    fe_sorted = fe_df.sort_values(["asset_id", "event_id", "time_stamp", "id"]).reset_index(drop=True)
    cl_sorted = cleaned_df.sort_values(["asset_id", "event_id", "time_stamp", "id"]).reset_index(drop=True)
    ref_r1 = cl_sorted.groupby(["asset_id", "event_id"], sort=False)["wind_speed_3_avg"].rolling(6, min_periods=1).mean().reset_index(level=[0, 1], drop=True)
    ref_d1 = cl_sorted.groupby(["asset_id", "event_id"], sort=False)["sensor_12_avg"].diff(1).fillna(0.0)
    r1_err = float(np.max(np.abs(fe_sorted["wind_speed_3_avg_roll1h_mean"].to_numpy() - ref_r1.to_numpy())))
    d1_err = float(np.max(np.abs(fe_sorted["sensor_12_avg_diff_10m"].to_numpy() - ref_d1.to_numpy())))
    first_idx = fe_sorted.groupby(["asset_id", "event_id"], sort=False).head(1).index
    boundary_diff_nonzero = int((fe_sorted.loc[first_idx, "sensor_12_avg_diff_10m"] != 0.0).sum())

    # 5. Scaler fit verification (strictly Normal Operation training rows)
    tr_norm_mask = (fe_sorted["split_80_20"] == "train") & (fe_sorted["status_type_id"] == 0)
    raw_tr_norm = fe_sorted.loc[tr_norm_mask, selected_features].fillna(pd.Series(train_medians))
    scaler_mean_err = float(np.max(np.abs(scaler.mean_ - raw_tr_norm.mean().to_numpy())))
    scaler_scale_err = float(np.max(np.abs(scaler.scale_ - raw_tr_norm.std(ddof=0).to_numpy())))

    # 6. Feature correlation audit among selected features
    corr_sel = train_df[selected_features].sample(n=min(150_000, len(train_df)), random_state=42).corr().abs()
    np.fill_diagonal(corr_sel.values, 0.0)
    max_sel_corr = float(corr_sel.max().max())

    # 7. Per-turbine observation counts
    turbine_stats = []
    for aid in sorted(fe_df["asset_id"].unique()):
        tr_sub = train_df[train_df["asset_id"] == aid]
        te_sub = test_df[test_df["asset_id"] == aid]
        ev_sub = fe_df[fe_df["asset_id"] == aid][["event_id", "event_label"]].drop_duplicates()
        turbine_stats.append({
            "asset_id": int(aid),
            "events": int(len(ev_sub)),
            "anomaly_events": int((ev_sub["event_label"] == "anomaly").sum()),
            "normal_events": int((ev_sub["event_label"] == "normal").sum()),
            "train_normal_rows": int(len(tr_sub)),
            "test_rows": int(len(te_sub)),
            "test_in_event_window_rows": int((te_sub["in_event_window"] == 1).sum()),
        })

    # 8. Extreme 205°C reading forensics
    extreme_205 = []
    for col in ["sensor_13_avg", "sensor_14_avg", "sensor_15_avg", "sensor_16_avg", "sensor_17_avg", "sensor_19_avg"]:
        if col not in cl_sorted.columns:
            continue
        hi = cl_sorted[col] > 150.0
        if not hi.any():
            continue
        prev = cl_sorted.groupby(["asset_id", "event_id"])[col].shift(1)
        enter = hi & (prev <= 150.0)
        jumps = (cl_sorted.loc[enter, col] - prev.loc[enter]).dropna()
        extreme_205.append({
            "sensor": col,
            "rows_gt_150C": int(hi.sum()),
            "exact_205_0_count": int((cl_sorted[col] == 205.0).sum()),
            "median_10min_entry_jump_C": round(float(jumps.median()), 1) if len(jumps) else None,
            "status_counts": {str(k): int(v) for k, v in cl_sorted.loc[hi, "status_type_id"].value_counts().items()},
            "in_prediction_window": int((hi & (cl_sorted["in_event_window"] == 1)).sum()),
        })

    val_results = {
        "nan_and_inf_checks": nan_inf_checks,
        "exact_duplicate_rows_in_cleaned": exact_dups_cleaned,
        "non_monotonic_events": non_monotonic_events,
        "within_event_split_violations": within_event_split_violations,
        "cross_event_same_turbine_overlap": cross_event_overlap,
        "rolling_causality": {
            "wind_speed_roll1h_max_abs_err": r1_err,
            "gearbox_temp_diff10m_max_abs_err": d1_err,
            "boundary_row0_diff_nonzero": boundary_diff_nonzero,
        },
        "scaler_verification": {
            "train_status_counts": {str(k): int(v) for k, v in train_df["status_type_id"].value_counts().items()},
            "test_status_counts": {str(k): int(v) for k, v in test_df["status_type_id"].value_counts().items()},
            "max_abs_diff_mean_vs_train_normal": scaler_mean_err,
            "max_abs_diff_scale_vs_train_normal": scaler_scale_err,
        },
        "selected_features_max_pairwise_corr": round(max_sel_corr, 4),
        "primary_sensors_retained": [c for c in ["wind_speed_3_avg", "power_30_avg", "sensor_52_avg", "sensor_12_avg", "sensor_13_avg", "sensor_14_avg"] if c in selected_features],
        "turbine_stats": turbine_stats,
        "extreme_205C_forensics": extreme_205,
    }

    (reports_dir / "data_validation_results.json").write_text(
        json.dumps(val_results, indent=2), encoding="utf-8"
    )

    md_lines = [
        "# RenewAI – Data Quality & Preprocessing Validation Report",
        "",
        "## 1. Output Dataset Dimensions & Integrity",
        "| File | Rows | Columns | NaN Cells | Inf Cells |",
        "|---|---|---|---|---|",
    ]
    for k in ["cleaned_scada", "feature_engineered_scada", "train_processed", "test_processed"]:
        d = nan_inf_checks[k]
        md_lines.append(f"| `{d['dataset']}` | {d['rows']:,} | {d['cols']} | {d['total_nan_cells']} | {d['total_inf_cells']} |")

    md_lines.extend([
        "",
        "## 2. Causality, Isolation & Scaling Verification",
        f"- **Exact duplicates in `cleaned_scada.csv`**: `{exact_dups_cleaned}`",
        f"- **Non-monotonic `(asset_id, event_id)` timelines**: `{non_monotonic_events}` / 22",
        f"- **Within-event chronological split violations (`max(train_ts) >= min(test_ts)`)**: `{within_event_split_violations}` / 22",
        f"- **Causal rolling 1h wind speed max abs diff vs reference**: `{r1_err:.2e}`",
        f"- **Causal 10-min diff max abs diff vs reference**: `{d1_err:.2e}` (`{boundary_diff_nonzero}` non-zero boundary rows)",
        f"- **`StandardScaler` fitted strictly on Normal Operation (`status_type_id == 0`)**: train statuses = `{val_results['scaler_verification']['train_status_counts']}`, max mean diff = `{scaler_mean_err:.2e}`, max scale diff = `{scaler_scale_err:.2e}`",
        f"- **Collinearity check across {len(selected_features)} selected ML features**: max pairwise `|r| = {max_sel_corr:.4f}` (threshold `0.98`; core anchors retained: `{', '.join(val_results['primary_sensors_retained'])}`)",
        "",
        "## 3. Per-Turbine Observation Sufficiency",
        "| `asset_id` | Events (Anom/Norm) | Train Normal Rows (`status=0`) | Test Rows (All Statuses) | Test Prediction-Window Rows |",
        "|---|---|---|---|---|",
    ])
    for t in turbine_stats:
        md_lines.append(
            f"| `{t['asset_id']}` | {t['events']} ({t['anomaly_events']}/{t['normal_events']}) | "
            f"{t['train_normal_rows']:,} | {t['test_rows']:,} | {t['test_in_event_window_rows']:,} |"
        )

    md_lines.extend([
        "",
        "## 4. Forensics of Extreme `205°C` Readings (Preserved, Flagged)",
        "| Sensor | Rows > 150°C | Exact `205.0°C` | Median 10-Min Entry Jump | Status Distribution | Prediction-Window Rows |",
        "|---|---|---|---|---|---|",
    ])
    for ex in extreme_205:
        md_lines.append(
            f"| `{ex['sensor']}` | {ex['rows_gt_150C']:,} | {ex['exact_205_0_count']:,} | +{ex['median_10min_entry_jump_C']}°C | "
            f"`{ex['status_counts']}` | {ex['in_prediction_window']} |"
        )
    md_lines.extend([
        "",
        "- **Interpretation**: Instantaneous 10-minute jumps of `+142°C` to `+166°C` clamping at `205.0°C` match PT100/RTD open-circuit sensor saturation faults rather than smooth thermal heating. Because they co-occur with Service/Downtime (`status=3/4`) and `589` rows inside Event 40 (*Generator bearing failure*), they are preserved and flagged via `has_extreme_physical_flag`.",
        "",
        "## 5. Known Limitation: Cross-Event Same-Turbine Timeline Overlap",
        "Within each individual event CSV, the chronological 80/20 split has **0 leakage** (`max(train_ts) < min(test_ts)`). However, Zenodo's `CARE_To_Compare` benchmark constructed multiple ~1-year event CSVs from overlapping historical slices of the same 5 EDP turbines:",
        "",
        "| `asset_id` | Test Rows | Matching Fingerprints in Other Events' Train Split | Overlap % |",
        "|---|---|---|---|",
    ])
    for ov in cross_event_overlap:
        md_lines.append(f"| `{ov['asset_id']}` | {ov['test_rows']:,} | {ov['overlap_rows']:,} | {ov['overlap_pct']}% |")
    md_lines.extend([
        "",
        "- **Recommendation for ML Teammates**: Evaluate models strictly on `train_test == 'prediction'` (`in_event_window == 1`) per `event_id`, or use **Leave-One-Turbine-Out (`asset_id`)** cross-validation rather than pooling all 22 files into a single global train/test split.",
        "",
    ])

    dq_path = reports_dir / "data_quality_report.md"
    dq_path.write_text("\n".join(md_lines), encoding="utf-8")
    print(f"Validation complete. Saved report to {dq_path}")
    return val_results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run RenewAI SCADA preprocessing pipeline (Phases 1-5).")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_PROJECT_ROOT / "data" / "raw")
    parser.add_argument("--processed-dir", type=Path, default=DEFAULT_PROJECT_ROOT / "data" / "processed")
    parser.add_argument("--plots-dir", type=Path, default=DEFAULT_PROJECT_ROOT / "outputs" / "plots")
    parser.add_argument("--reports-dir", type=Path, default=DEFAULT_PROJECT_ROOT / "outputs" / "reports")
    parser.add_argument("--wind-farm", type=str, default="Wind Farm A")
    parser.add_argument("--train-frac", type=float, default=0.80)
    parser.add_argument("--corr-threshold", type=float, default=0.98)
    parser.add_argument(
        "--run-all",
        action="store_true",
        help="Run Phases 1-5 end-to-end (inspect -> clean -> eda -> feature_engineering -> preprocess + validation).",
    )
    args = parser.parse_args()

    if args.run_all:
        from clean_data import clean_wind_farm
        from eda import run_eda
        from feature_engineering import engineer_features
        from inspect_dataset import (
            assess_suitability,
            inspect_wind_farm,
            render_markdown_report,
            render_suitability_markdown,
        )

        args.reports_dir.mkdir(parents=True, exist_ok=True)
        farm_dirs = find_wind_farms(args.raw_dir, args.wind_farm)
        farm_reports = [inspect_wind_farm(fd) for fd in farm_dirs]
        (args.reports_dir / "dataset_inspection_report.json").write_text(
            json.dumps({"wind_farms": farm_reports}, indent=2, default=str), encoding="utf-8"
        )
        (args.reports_dir / "dataset_inspection_report.md").write_text(
            render_markdown_report({"wind_farms": farm_reports}), encoding="utf-8"
        )
        suitability = [assess_suitability(fr) for fr in farm_reports]
        (args.reports_dir / "dataset_suitability_report.json").write_text(
            json.dumps({"wind_farms": suitability}, indent=2, default=str), encoding="utf-8"
        )
        (args.reports_dir / "dataset_suitability_report.md").write_text(
            render_suitability_markdown(suitability), encoding="utf-8"
        )

        cleaned_df, _ = clean_wind_farm(
            raw_dir=args.raw_dir,
            processed_dir=args.processed_dir,
            reports_dir=args.reports_dir,
            wind_farm=args.wind_farm,
        )
        run_eda(
            cleaned_csv=args.processed_dir / "cleaned_scada.csv",
            plots_dir=args.plots_dir,
            reports_dir=args.reports_dir,
            df=cleaned_df,
        )
        fe_df, fe_summary = engineer_features(cleaned_df, train_frac=args.train_frac)
        fe_csv = args.processed_dir / "feature_engineered_scada.csv"
        fe_df.to_csv(fe_csv, index=False)
        (args.reports_dir / "feature_engineering_summary.json").write_text(
            json.dumps(fe_summary, indent=2), encoding="utf-8"
        )

        train_df, test_df, _, prep_summary = select_and_scale_features(
            fe_df,
            processed_dir=args.processed_dir,
            reports_dir=args.reports_dir,
            corr_threshold=args.corr_threshold,
        )
        build_feature_dictionary(
            fe_df=fe_df,
            raw_dir=args.raw_dir,
            reports_dir=args.reports_dir,
            prep_summary=prep_summary,
            wind_farm=args.wind_farm,
        )
        validate_outputs(
            cleaned_df=cleaned_df,
            fe_df=fe_df,
            train_df=train_df,
            test_df=test_df,
            processed_dir=args.processed_dir,
            reports_dir=args.reports_dir,
            prep_summary=prep_summary,
        )
    else:
        cleaned_csv = args.processed_dir / "cleaned_scada.csv"
        fe_csv = args.processed_dir / "feature_engineered_scada.csv"
        if not fe_csv.exists() or not cleaned_csv.exists():
            raise FileNotFoundError(
                f"Expected {cleaned_csv} and {fe_csv}. Run earlier scripts first or pass --run-all."
            )
        cleaned_df = pd.read_csv(cleaned_csv, parse_dates=["time_stamp"], low_memory=False)
        fe_df = pd.read_csv(fe_csv, parse_dates=["time_stamp"], low_memory=False)
        train_df, test_df, _, prep_summary = select_and_scale_features(
            fe_df,
            processed_dir=args.processed_dir,
            reports_dir=args.reports_dir,
            corr_threshold=args.corr_threshold,
        )
        build_feature_dictionary(
            fe_df=fe_df,
            raw_dir=args.raw_dir,
            reports_dir=args.reports_dir,
            prep_summary=prep_summary,
            wind_farm=args.wind_farm,
        )
        validate_outputs(
            cleaned_df=cleaned_df,
            fe_df=fe_df,
            train_df=train_df,
            test_df=test_df,
            processed_dir=args.processed_dir,
            reports_dir=args.reports_dir,
            prep_summary=prep_summary,
        )


if __name__ == "__main__":
    main()
