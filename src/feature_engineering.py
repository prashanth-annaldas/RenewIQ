"""Phase 4: Causal Time-Series Feature Engineering Module.

Engineers domain-relevant wind turbine SCADA features strictly per
(asset_id, event_id) without mixing turbines or timelines and without using
future observations. Window lengths are calibrated to the observed 10-minute
sampling frequency (6 steps = 1 hour, 36 steps = 6 hours).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from inspect_dataset import DEFAULT_PROJECT_ROOT

# 10-minute sampling -> 6 steps = 1h, 36 steps = 6h
WINDOW_1H = 6
WINDOW_6H = 36

ANGLE_COLUMNS = [
    "sensor_1_avg",   # Wind absolute direction
    "sensor_2_avg",   # Wind relative direction
    "sensor_5_avg",   # Pitch angle
    "sensor_42_avg",  # Nacelle direction
]

ROLLING_TARGET_SENSORS = [
    "wind_speed_3_avg",
    "power_30_avg",
    "sensor_52_avg",  # Rotor rpm
    "sensor_18_avg",  # Generator rpm
    "sensor_11_avg",  # Gearbox HSS bearing temp
    "sensor_12_avg",  # Gearbox oil temp
    "sensor_13_avg",  # Generator bearing 2 (DE) temp
    "sensor_14_avg",  # Generator bearing 1 (NDE) temp
    "sensor_15_avg",  # Generator stator winding ph1 temp
    "sensor_38_avg",  # HV transformer ph L1 temp
    "sensor_41_avg",  # Hydraulic oil temp
]

RATE_OF_CHANGE_SENSORS = [
    "wind_speed_3_avg",
    "power_30_avg",
    "sensor_52_avg",
    "sensor_11_avg",
    "sensor_12_avg",
    "sensor_13_avg",
    "sensor_14_avg",
    "sensor_15_avg",
    "sensor_38_avg",
    "sensor_41_avg",
]


def compute_chronological_train_mask(df: pd.DataFrame, train_frac: float = 0.80) -> pd.Series:
    """Assign each row to chronological train (first 80%) or test (last 20%) per (asset_id, event_id)."""
    pos_in_group = df.groupby(["asset_id", "event_id"]).cumcount()
    group_size = df.groupby(["asset_id", "event_id"])["time_stamp"].transform("size")
    cutoff = np.floor(group_size * train_frac).astype(int)
    return pos_in_group < cutoff


def _fit_power_curve_lookup(
    df: pd.DataFrame,
    train_mask: pd.Series,
    wind_col: str = "wind_speed_3_avg",
    power_col: str = "power_30_avg",
    bin_width: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit an empirical median power curve strictly on training Normal Operation rows."""
    fit_mask = train_mask.copy()
    if "status_type_id" in df.columns:
        fit_mask &= df["status_type_id"] == 0
    sub = df.loc[fit_mask, [wind_col, power_col]].dropna()
    if sub.empty:
        return np.array([0.0, 30.0]), np.array([0.0, 0.0])

    max_ws = float(np.ceil(max(sub[wind_col].max(), 25.0)))
    edges = np.arange(0.0, max_ws + bin_width, bin_width)
    binned = pd.cut(sub[wind_col], bins=edges, include_lowest=True)
    med = sub.groupby(binned, observed=True)[power_col].median().dropna()
    if med.empty:
        return np.array([0.0, 30.0]), np.array([0.0, 0.0])

    centers = np.array([float(iv.mid) for iv in med.index], dtype=np.float64)
    values = med.to_numpy(dtype=np.float64)
    return centers, values


def engineer_features(
    df: pd.DataFrame,
    train_frac: float = 0.80,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Create causal, turbine/event-isolated time-series features from cleaned SCADA data."""
    df = df.sort_values(["asset_id", "event_id", "time_stamp", "id"]).reset_index(drop=True).copy()
    cols = set(df.columns)
    created_features: list[str] = []

    train_mask = compute_chronological_train_mask(df, train_frac=train_frac)
    df["split_80_20"] = np.where(train_mask, "train", "test")

    # 1. Circular angle encoding (sin / cos) to eliminate 0/360 and -180/+180 wrap discontinuities
    encoded_angles: list[str] = []
    for acol in ANGLE_COLUMNS:
        if acol in cols:
            rad = np.deg2rad(df[acol].to_numpy(dtype=np.float64))
            sin_name = f"{acol}_sin"
            cos_name = f"{acol}_cos"
            df[sin_name] = np.sin(rad).astype(np.float32)
            df[cos_name] = np.cos(rad).astype(np.float32)
            created_features.extend([sin_name, cos_name])
            encoded_angles.append(acol)

    # 2. Causal rolling mean and rolling std per (asset_id, event_id)
    grp_cols = ["asset_id", "event_id"]
    for col in ROLLING_TARGET_SENSORS:
        if col not in cols:
            continue
        grouped = df.groupby(grp_cols, sort=False)[col]
        rm_1h = grouped.rolling(window=WINDOW_1H, min_periods=1).mean().reset_index(level=[0, 1], drop=True)
        rs_1h = grouped.rolling(window=WINDOW_1H, min_periods=1).std().fillna(0.0).reset_index(level=[0, 1], drop=True)
        rm_6h = grouped.rolling(window=WINDOW_6H, min_periods=1).mean().reset_index(level=[0, 1], drop=True)
        rs_6h = grouped.rolling(window=WINDOW_6H, min_periods=1).std().fillna(0.0).reset_index(level=[0, 1], drop=True)

        df[f"{col}_roll1h_mean"] = rm_1h.astype(np.float32)
        df[f"{col}_roll1h_std"] = rs_1h.astype(np.float32)
        df[f"{col}_roll6h_mean"] = rm_6h.astype(np.float32)
        df[f"{col}_roll6h_std"] = rs_6h.astype(np.float32)
        created_features.extend([
            f"{col}_roll1h_mean",
            f"{col}_roll1h_std",
            f"{col}_roll6h_mean",
            f"{col}_roll6h_std",
        ])

    # 3. Causal rate of change (10-min 1-step diff and 1-hour 6-step diff)
    for col in RATE_OF_CHANGE_SENSORS:
        if col not in cols:
            continue
        grouped = df.groupby(grp_cols, sort=False)[col]
        d1 = grouped.diff(periods=1).fillna(0.0)
        d6 = grouped.diff(periods=WINDOW_1H).fillna(0.0)
        df[f"{col}_diff_10m"] = d1.astype(np.float32)
        df[f"{col}_diff_1h"] = d6.astype(np.float32)
        created_features.extend([f"{col}_diff_10m", f"{col}_diff_1h"])

    # 4. Temperature differentials & phase thermal spreads
    temp_pairs = [
        ("gearbox_oil_minus_ambient", "sensor_12_avg", "sensor_0_avg"),
        ("gearbox_bearing_minus_oil", "sensor_11_avg", "sensor_12_avg"),
        ("gen_bearing_de_minus_ambient", "sensor_13_avg", "sensor_0_avg"),
        ("gen_bearing_nde_minus_ambient", "sensor_14_avg", "sensor_0_avg"),
        ("gen_bearing_de_nde_diff", "sensor_13_avg", "sensor_14_avg"),
        ("stator_ph1_minus_ambient", "sensor_15_avg", "sensor_0_avg"),
        ("hv_transformer_l1_minus_ambient", "sensor_38_avg", "sensor_0_avg"),
        ("hydraulic_oil_minus_ambient", "sensor_41_avg", "sensor_0_avg"),
        ("nacelle_minus_ambient", "sensor_43_avg", "sensor_0_avg"),
    ]
    for feat_name, col_a, col_b in temp_pairs:
        if {col_a, col_b} <= cols:
            df[feat_name] = (df[col_a] - df[col_b]).astype(np.float32)
            created_features.append(feat_name)

    if {"sensor_15_avg", "sensor_16_avg", "sensor_17_avg"} <= cols:
        stator_vals = df[["sensor_15_avg", "sensor_16_avg", "sensor_17_avg"]]
        df["stator_phase_temp_spread"] = (stator_vals.max(axis=1) - stator_vals.min(axis=1)).astype(np.float32)
        created_features.append("stator_phase_temp_spread")

    if {"sensor_38_avg", "sensor_39_avg", "sensor_40_avg"} <= cols:
        xfmr_vals = df[["sensor_38_avg", "sensor_39_avg", "sensor_40_avg"]]
        df["hv_transformer_phase_temp_spread"] = (xfmr_vals.max(axis=1) - xfmr_vals.min(axis=1)).astype(np.float32)
        created_features.append("hv_transformer_phase_temp_spread")

    # 5. Power deviation from expected operating behaviour (fit ONLY on training Normal rows)
    power_curve_meta: dict[str, Any] = {}
    if {"wind_speed_3_avg", "power_30_avg"} <= cols:
        centers, values = _fit_power_curve_lookup(df, train_mask)
        ws_vals = df["wind_speed_3_avg"].to_numpy(dtype=np.float64)
        expected_p = np.interp(ws_vals, centers, values)
        residual = df["power_30_avg"].to_numpy(dtype=np.float64) - expected_p
        df["expected_power_from_wind"] = expected_p.astype(np.float32)
        df["power_curve_residual"] = residual.astype(np.float32)
        df["abs_power_curve_residual"] = np.abs(residual).astype(np.float32)
        created_features.extend([
            "expected_power_from_wind",
            "power_curve_residual",
            "abs_power_curve_residual",
        ])
        power_curve_meta = {
            "num_wind_speed_bins": len(centers),
            "fitted_strictly_on": "train split (first 80% per event) with status_type_id == 0",
        }

    # 6. Relevant cross-sensor operating relationships
    if {"wind_speed_3_avg", "wind_speed_4_avg"} <= cols:
        df["wind_speed_anemometer_diff"] = (df["wind_speed_3_avg"] - df["wind_speed_4_avg"]).astype(np.float32)
        created_features.append("wind_speed_anemometer_diff")

    if {"power_30_avg", "power_29_avg"} <= cols:
        denom = df["power_29_avg"].to_numpy(dtype=np.float64)
        numer = df["power_30_avg"].to_numpy(dtype=np.float64)
        ratio = np.where(denom > 0.01, numer / np.maximum(denom, 0.01), 0.0)
        df["active_to_possible_power_ratio"] = np.clip(ratio, -0.5, 2.0).astype(np.float32)
        created_features.append("active_to_possible_power_ratio")

    if {"sensor_18_avg", "sensor_52_avg"} <= cols:
        rotor = df["sensor_52_avg"].to_numpy(dtype=np.float64)
        gen = df["sensor_18_avg"].to_numpy(dtype=np.float64)
        gear_ratio = np.where(rotor > 1.0, gen / np.maximum(rotor, 1.0), 0.0)
        df["drivetrain_speed_ratio"] = np.clip(gear_ratio, 0.0, 500.0).astype(np.float32)
        created_features.append("drivetrain_speed_ratio")

    if {"sensor_23_avg", "sensor_24_avg", "sensor_25_avg"} <= cols:
        df["current_phase_imbalance_std"] = (
            df[["sensor_23_avg", "sensor_24_avg", "sensor_25_avg"]].std(axis=1).astype(np.float32)
        )
        created_features.append("current_phase_imbalance_std")

    if {"sensor_32_avg", "sensor_33_avg", "sensor_34_avg"} <= cols:
        df["voltage_phase_imbalance_std"] = (
            df[["sensor_32_avg", "sensor_33_avg", "sensor_34_avg"]].std(axis=1).astype(np.float32)
        )
        created_features.append("voltage_phase_imbalance_std")

    summary = {
        "rows": len(df),
        "total_columns_after_engineering": df.shape[1],
        "num_created_features": len(created_features),
        "created_features": created_features,
        "encoded_circular_angles": encoded_angles,
        "rolling_windows_steps": {"1h": WINDOW_1H, "6h": WINDOW_6H},
        "power_curve_fit": power_curve_meta,
    }
    return df, summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Engineer SCADA time-series features.")
    parser.add_argument("--cleaned-csv", type=Path, default=DEFAULT_PROJECT_ROOT / "data" / "processed" / "cleaned_scada.csv")
    parser.add_argument("--processed-dir", type=Path, default=DEFAULT_PROJECT_ROOT / "data" / "processed")
    parser.add_argument("--reports-dir", type=Path, default=DEFAULT_PROJECT_ROOT / "outputs" / "reports")
    parser.add_argument("--train-frac", type=float, default=0.80)
    args = parser.parse_args()

    df = pd.read_csv(args.cleaned_csv, parse_dates=["time_stamp"], low_memory=False)
    fe_df, summary = engineer_features(df, train_frac=args.train_frac)

    args.processed_dir.mkdir(parents=True, exist_ok=True)
    args.reports_dir.mkdir(parents=True, exist_ok=True)

    out_csv = args.processed_dir / "feature_engineered_scada.csv"
    fe_df.to_csv(out_csv, index=False)

    out_json = args.reports_dir / "feature_engineering_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(
        f"Feature engineering complete: {summary['num_created_features']} new features created "
        f"(total columns: {summary['total_columns_after_engineering']}). Saved to {out_csv}"
    )


if __name__ == "__main__":
    main()
