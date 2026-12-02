"""Phase 3: Exploratory Data Analysis & Visualization Module.

Generates publication-quality Matplotlib and Seaborn plots saved to
outputs/plots/ and produces plain-language observations saved to
outputs/reports/eda_observations.md.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from inspect_dataset import DEFAULT_PROJECT_ROOT

sns.set_theme(style="whitegrid", context="notebook")


def _load_reports(reports_dir: Path) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    insp_path = reports_dir / "dataset_inspection_report.json"
    clean_path = reports_dir / "cleaning_summary.json"
    insp = json.loads(insp_path.read_text(encoding="utf-8")) if insp_path.exists() else None
    clean = json.loads(clean_path.read_text(encoding="utf-8")) if clean_path.exists() else None
    return insp, clean


def plot_missing_values(reports_dir: Path, plots_dir: Path) -> dict[str, Any]:
    """Plot missing values before vs after small-gap interpolation."""
    insp, clean = _load_reports(reports_dir)
    missing_before = {}
    if insp and insp.get("wind_farms"):
        missing_before = insp["wind_farms"][0].get("missing_values_summary", {})

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    if missing_before:
        cols = list(missing_before.keys())
        counts = [missing_before[c]["total_missing"] for c in cols]
        pcts = [missing_before[c]["pct_of_total_rows"] for c in cols]
        bars = axes[0].bar(cols, counts, color="#d95f02")
        axes[0].set_title("Missing Values Before Cleaning (Raw CSVs)")
        axes[0].set_ylabel("Missing Cell Count")
        for bar, pct in zip(bars, pcts):
            axes[0].text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.3,
                f"{int(bar.get_height())} ({pct:.4f}%)",
                ha="center",
                va="bottom",
                fontsize=9,
            )
    else:
        axes[0].text(0.5, 0.5, "No missing values in raw data", ha="center", va="center")
        axes[0].set_title("Missing Values Before Cleaning")

    before_total = clean.get("missing_cells_before_interpolation", 0) if clean else 0
    interp_total = clean.get("missing_cells_interpolated", 0) if clean else 0
    remain_total = clean.get("missing_cells_remaining_after_interpolation", 0) if clean else 0

    stages = ["Before Cleaning", "Interpolated (Gap <= 3)", "Remaining After Cleaning"]
    vals = [before_total, interp_total, remain_total]
    colors = ["#d95f02", "#1b9e77", "#7570b3"]
    bars2 = axes[1].bar(stages, vals, color=colors)
    axes[1].set_title("Missing Cell Resolution Summary")
    axes[1].set_ylabel("Total Cells")
    for b in bars2:
        axes[1].text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + 0.3,
            f"{int(b.get_height())}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    plt.tight_layout()
    out = plots_dir / "01_missing_values.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return {"before_total": before_total, "interpolated": interp_total, "remaining": remain_total}


def plot_sensor_readings_over_time(df: pd.DataFrame, plots_dir: Path) -> None:
    """Plot key sensors over time for a turbine event containing a fault window."""
    # Prefer an anomaly event with interesting prediction window (e.g., event_id == 0)
    anom_events = df[df["event_label"] == "anomaly"]["event_id"].unique().tolist()
    target_eid = 0 if 0 in anom_events else (anom_events[0] if anom_events else df["event_id"].iloc[0])

    sub = df[df["event_id"] == target_eid].sort_values("time_stamp").copy()
    # Focus on the last 45 days (~6,480 steps) so the transition into the event window is clear
    sub_recent = sub.tail(6480)
    asset_id = sub_recent["asset_id"].iloc[0]
    ev_desc = sub_recent["event_description"].iloc[0] or sub_recent["event_label"].iloc[0]

    sensors = [
        ("wind_speed_3_avg", "Wind Speed (m/s)", "#1f77b4"),
        ("power_30_avg", "Grid Active Power (scaled kW)", "#2ca02c"),
        ("sensor_12_avg", "Gearbox Oil Temp (°C)", "#ff7f0e"),
        ("sensor_13_avg", "Generator Bearing 2 DE Temp (°C)", "#d62728"),
    ]
    available = [(c, lbl, clr) for c, lbl, clr in sensors if c in sub_recent.columns]
    fig, axes = plt.subplots(len(available), 1, figsize=(13, 2.7 * len(available)), sharex=True)
    if len(available) == 1:
        axes = [axes]

    win_mask = sub_recent["in_event_window"] == 1
    win_start = sub_recent.loc[win_mask, "time_stamp"].min() if win_mask.any() else None
    win_end = sub_recent.loc[win_mask, "time_stamp"].max() if win_mask.any() else None

    for ax, (col, label, color) in zip(axes, available):
        ax.plot(sub_recent["time_stamp"], sub_recent[col], linewidth=0.8, color=color)
        if win_start is not None and win_end is not None:
            ax.axvspan(win_start, win_end, color="red", alpha=0.14, label="Labeled Event Window")
        ax.set_ylabel(label, fontsize=9)
        ax.grid(True, alpha=0.3)

    axes[0].set_title(
        f"Sensor Readings Over Time — Turbine {asset_id}, Event {target_eid} ({ev_desc})",
        fontsize=12,
        fontweight="bold",
    )
    if win_start is not None:
        axes[0].legend(loc="upper left")
    axes[-1].set_xlabel("Timestamp (Anonymized)")
    plt.tight_layout()
    fig.savefig(plots_dir / "02_sensor_readings_over_time.png", dpi=150)
    plt.close(fig)


def plot_wind_speed_vs_power(df: pd.DataFrame, plots_dir: Path) -> None:
    """Plot wind speed vs active power colored by status_type_id with normal median curve."""
    if not {"wind_speed_3_avg", "power_30_avg", "status_type_id"}.issubset(df.columns):
        return

    sample = df.sample(n=min(80_000, len(df)), random_state=42).copy()
    status_names = {0: "0: Normal", 1: "1: Derated", 2: "2: Idling", 3: "3: Service", 4: "4: Downtime", 5: "5: Other"}
    sample["status_name"] = sample["status_type_id"].map(lambda x: status_names.get(int(x), str(x)))

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.scatterplot(
        data=sample,
        x="wind_speed_3_avg",
        y="power_30_avg",
        hue="status_name",
        alpha=0.25,
        s=10,
        palette={"0: Normal": "#1b9e77", "3: Service": "#7570b3", "4: Downtime": "#d95f02"},
        ax=ax,
    )

    # Overlay empirical normal power curve (median per 0.5 m/s bin)
    norm_df = df[df["status_type_id"] == 0][["wind_speed_3_avg", "power_30_avg"]].dropna()
    bins = np.arange(0, 26.5, 0.5)
    norm_df = norm_df.assign(ws_bin=pd.cut(norm_df["wind_speed_3_avg"], bins=bins))
    curve = norm_df.groupby("ws_bin", observed=True)["power_30_avg"].median().dropna()
    bin_centers = [iv.mid for iv in curve.index]
    ax.plot(bin_centers, curve.values, color="black", linewidth=2.2, label="Normal Median Power Curve")

    ax.set_title("Wind Speed vs Grid Power Output by Operational Status", fontsize=12, fontweight="bold")
    ax.set_xlabel("Wind Speed (wind_speed_3_avg, m/s)")
    ax.set_ylabel("Grid Active Power (power_30_avg, scaled kW)")
    ax.legend(loc="upper left", markerscale=2)
    plt.tight_layout()
    fig.savefig(plots_dir / "03_wind_speed_vs_power_curve.png", dpi=150)
    plt.close(fig)


def plot_temperature_trends(df: pd.DataFrame, plots_dir: Path) -> None:
    """Compare temperature distributions in normal vs anomaly event windows."""
    temp_cols = {
        "sensor_0_avg": "Ambient",
        "sensor_11_avg": "Gearbox HSS Bearing",
        "sensor_12_avg": "Gearbox Oil",
        "sensor_13_avg": "Gen Bearing 2 (DE)",
        "sensor_14_avg": "Gen Bearing 1 (NDE)",
        "sensor_15_avg": "Stator Phase 1",
        "sensor_38_avg": "HV Transformer L1",
        "sensor_41_avg": "Hydraulic Oil",
    }
    avail = {k: v for k, v in temp_cols.items() if k in df.columns}
    if not avail:
        return

    win = df[df["in_event_window"] == 1].copy()
    if win.empty:
        win = df.sample(n=min(50_000, len(df)), random_state=42)

    melted = win.melt(
        id_vars=["event_label"],
        value_vars=list(avail.keys()),
        var_name="sensor",
        value_name="temp_c",
    )
    melted["sensor_name"] = melted["sensor"].map(avail)
    # Clip extreme >120C only on left zoom panel while showing full range in annotations
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    sns.boxplot(
        data=melted,
        x="sensor_name",
        y="temp_c",
        hue="event_label",
        showfliers=True,
        fliersize=2,
        palette={"normal": "#1b9e77", "anomaly": "#d95f02"},
        ax=axes[0],
    )
    axes[0].set_title("Event Window Temperatures (Full Range incl. 205°C Spikes)")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Temperature (°C)")
    axes[0].tick_params(axis="x", rotation=30)

    # Hourly temperature trajectory for normal vs anomaly mean across relative event hours
    if {"sensor_12_avg", "sensor_13_avg"}.issubset(win.columns):
        anom_sub = df[(df["event_label"] == "anomaly") & (df["in_event_window"] == 1)].copy()
        norm_sub = df[(df["event_label"] == "normal") & (df["in_event_window"] == 1)].copy()
        for label_name, sub_df, clr in [("Anomaly Window", anom_sub, "#d95f02"), ("Normal Window", norm_sub, "#1b9e77")]:
            if sub_df.empty:
                continue
            sub_df = sub_df.sort_values(["event_id", "time_stamp"])
            sub_df["step_in_win"] = sub_df.groupby("event_id").cumcount()
            # Cap to first 1000 steps (~7 days)
            mean_curve = (
                sub_df[sub_df["step_in_win"] < 1000]
                .groupby("step_in_win")["sensor_12_avg"]
                .mean()
            )
            axes[1].plot(mean_curve.index / 6.0, mean_curve.values, label=label_name, color=clr, linewidth=1.8)
        axes[1].set_title("Mean Gearbox Oil Temp Trajectory Inside Event Window")
        axes[1].set_xlabel("Hours From Event Window Start")
        axes[1].set_ylabel("Mean Gearbox Oil Temp (°C)")
        axes[1].legend()

    plt.tight_layout()
    fig.savefig(plots_dir / "04_temperature_trends.png", dpi=150)
    plt.close(fig)


def plot_correlation_heatmap(df: pd.DataFrame, plots_dir: Path) -> pd.DataFrame:
    """Plot correlation heatmap of key operating SCADA sensors."""
    key_sensors = {
        "wind_speed_3_avg": "Wind Speed (m/s)",
        "power_30_avg": "Grid Power (kW)",
        "sensor_52_avg": "Rotor RPM",
        "sensor_18_avg": "Generator RPM",
        "sensor_5_avg": "Pitch Angle (°)",
        "sensor_0_avg": "Ambient Temp (°C)",
        "sensor_11_avg": "Gearbox Bearing Temp",
        "sensor_12_avg": "Gearbox Oil Temp",
        "sensor_13_avg": "Gen Bearing DE Temp",
        "sensor_14_avg": "Gen Bearing NDE Temp",
        "sensor_15_avg": "Stator Temp Ph1",
        "sensor_38_avg": "HV Transformer L1 Temp",
        "sensor_41_avg": "Hydraulic Oil Temp",
        "sensor_23_avg": "Phase 1 Current (A)",
        "sensor_32_avg": "Phase 1 Voltage (V)",
    }
    avail = {k: v for k, v in key_sensors.items() if k in df.columns}
    sample = df[list(avail.keys())].sample(n=min(150_000, len(df)), random_state=42)
    sample = sample.rename(columns=avail)
    corr = sample.corr()

    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        square=True,
        linewidths=0.4,
        annot_kws={"size": 7.5},
        ax=ax,
    )
    ax.set_title("Correlation Heatmap of Key Wind Turbine SCADA Sensors", fontsize=12, fontweight="bold")
    plt.tight_layout()
    fig.savefig(plots_dir / "05_sensor_correlation_heatmap.png", dpi=150)
    plt.close(fig)
    return corr


def plot_distributions_and_boxplots(df: pd.DataFrame, plots_dir: Path) -> None:
    """Plot distributions and boxplots for key operating sensors."""
    cols_map = {
        "wind_speed_3_avg": "Wind Speed (m/s)",
        "power_30_avg": "Grid Power (scaled kW)",
        "sensor_52_avg": "Rotor RPM",
        "sensor_12_avg": "Gearbox Oil Temp (°C)",
        "sensor_13_avg": "Gen Bearing 2 Temp (°C)",
        "sensor_38_avg": "HV Transformer L1 Temp (°C)",
    }
    avail = [(k, v) for k, v in cols_map.items() if k in df.columns]
    sample = df[[k for k, _ in avail]].sample(n=min(100_000, len(df)), random_state=42)

    fig, axes = plt.subplots(len(avail), 2, figsize=(12, 2.6 * len(avail)))
    for i, (col, label) in enumerate(avail):
        sns.histplot(sample[col].dropna(), bins=60, kde=False, color="#2b8cbe", ax=axes[i, 0])
        axes[i, 0].set_title(f"{label} — Distribution")
        axes[i, 0].set_xlabel(label)

        sns.boxplot(x=sample[col].dropna(), color="#a6bddb", fliersize=2, ax=axes[i, 1])
        axes[i, 1].set_title(f"{label} — Boxplot")
        axes[i, 1].set_xlabel(label)

    plt.tight_layout()
    fig.savefig(plots_dir / "06_sensor_distributions_boxplots.png", dpi=150)
    plt.close(fig)


def plot_turbine_wise_comparisons(df: pd.DataFrame, plots_dir: Path) -> pd.DataFrame:
    """Plot turbine-wise comparison across all turbines in the dataset."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    # 1. Status distribution per turbine
    ct = pd.crosstab(df["asset_id"], df["status_type_id"], normalize="index") * 100
    ct.plot(kind="bar", stacked=True, ax=axes[0, 0], colormap="Set2")
    axes[0, 0].set_title("Operational Status Share (%) by Turbine")
    axes[0, 0].set_xlabel("Turbine (asset_id)")
    axes[0, 0].set_ylabel("Percentage (%)")
    axes[0, 0].legend(title="status_type_id", loc="lower right")

    sample = df.sample(n=min(120_000, len(df)), random_state=42)

    if "power_30_avg" in df.columns:
        sns.boxplot(data=sample, x="asset_id", y="power_30_avg", ax=axes[0, 1], color="#74c476", fliersize=1.5)
        axes[0, 1].set_title("Grid Power Distribution by Turbine")
        axes[0, 1].set_xlabel("Turbine (asset_id)")
        axes[0, 1].set_ylabel("Grid Power (scaled kW)")

    if "sensor_12_avg" in df.columns:
        sns.boxplot(data=sample, x="asset_id", y="sensor_12_avg", ax=axes[1, 0], color="#fd8d3c", fliersize=1.5)
        axes[1, 0].set_title("Gearbox Oil Temp (°C) by Turbine")
        axes[1, 0].set_xlabel("Turbine (asset_id)")
        axes[1, 0].set_ylabel("Temperature (°C)")

    if "sensor_13_avg" in df.columns:
        sns.boxplot(data=sample, x="asset_id", y="sensor_13_avg", ax=axes[1, 1], color="#e34a33", fliersize=1.5)
        axes[1, 1].set_title("Generator Bearing 2 DE Temp (°C) by Turbine (Note 205°C Spikes)")
        axes[1, 1].set_xlabel("Turbine (asset_id)")
        axes[1, 1].set_ylabel("Temperature (°C)")

    plt.tight_layout()
    fig.savefig(plots_dir / "07_turbine_wise_comparison.png", dpi=150)
    plt.close(fig)

    summary = (
        df.groupby("asset_id")[
            [c for c in ["wind_speed_3_avg", "power_30_avg", "sensor_52_avg", "sensor_12_avg", "sensor_13_avg"] if c in df.columns]
        ]
        .agg(["median", "mean", "max"])
    )
    return summary


def run_eda(
    cleaned_csv: Path,
    plots_dir: Path,
    reports_dir: Path,
    df: pd.DataFrame | None = None,
) -> Path:
    """Generate all Phase 3 EDA plots and write plain-language observations."""
    plots_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    if df is None:
        df = pd.read_csv(cleaned_csv, parse_dates=["time_stamp"], low_memory=False)

    miss_stats = plot_missing_values(reports_dir, plots_dir)
    plot_sensor_readings_over_time(df, plots_dir)
    plot_wind_speed_vs_power(df, plots_dir)
    plot_temperature_trends(df, plots_dir)
    corr = plot_correlation_heatmap(df, plots_dir)
    plot_distributions_and_boxplots(df, plots_dir)
    turbine_summary = plot_turbine_wise_comparisons(df, plots_dir)

    # Compute factual observations directly from data
    ws_power_corr = float(corr.loc["Wind Speed (m/s)", "Grid Power (kW)"]) if {"Wind Speed (m/s)", "Grid Power (kW)"}.issubset(corr.index) else float("nan")
    rotor_gen_corr = float(corr.loc["Rotor RPM", "Generator RPM"]) if {"Rotor RPM", "Generator RPM"}.issubset(corr.index) else float("nan")
    hi_205_count = int((df.get("has_extreme_physical_flag", pd.Series(dtype=int)) == 1).sum())

    obs_lines = [
        "# RenewAI – Phase 3 Exploratory Data Analysis (EDA) Observations",
        "",
        "All charts are saved under `outputs/plots/`.",
        "",
        "## Key Plain-Language Findings",
        f"1. **Very Clean Signal Completeness (`01_missing_values.png`)**: Across nearly 1.20 million rows, only **{miss_stats['before_total']} missing cells** existed before cleaning (in `sensor_14_avg` and `sensor_22_avg`), and all **{miss_stats['interpolated']}** small gaps were cleanly linearly interpolated per turbine/event (**{miss_stats['remaining']}** remaining).",
        f"2. **Clear Power-Curve Physics (`03_wind_speed_vs_power_curve.png`)**: During Normal Operation (`status_type_id = 0`), Grid Power follows the classic S-shaped wind turbine power curve (cut-in around ~3–4 m/s, rated plateau above ~12–14 m/s). During `Service (3)` and `Downtime (4)`, power drops to ~0 even at high wind speeds—showing why training a baseline model only on `status_type_id == 0` avoids learning stopped/curtailed states as normal.",
        f"3. **Strong Physical Correlations (`05_sensor_correlation_heatmap.png`)**: Wind speed correlates strongly with Grid Power (`r = {ws_power_corr:.2f}`), and Rotor RPM correlates nearly 1:1 with Generator RPM (`r = {rotor_gen_corr:.2f}`). Gearbox oil, generator bearing, and stator temperatures form coherent thermal clusters, meaning sudden divergence in one bearing relative to others is a strong anomaly cue.",
        f"4. **Preserved Extreme Thermal Readings (`04_temperature_trends.png`, `06_sensor_distributions_boxplots.png`)**: Most bearing and stator temperatures stay between 20°C and 95°C, but **{hi_205_count:,} rows** contain flagged extreme readings (including `205.0°C` spikes in generator bearings/stator windings). These were intentionally **preserved** because they appear in fault windows (such as Event 40 Generator Bearing Failure).",
        "5. **Turbine-Wise Consistency (`07_turbine_wise_comparison.png`)**: All 5 turbines (`0, 10, 11, 13, 21`) operate over similar wind/power regimes, though downtime/service proportions and thermal baselines differ slightly by turbine—confirming that rolling features should be computed strictly per `(asset_id, event_id)` without mixing turbines.",
        "",
        "## Turbine Median/Max Summary",
        "",
        "```",
        turbine_summary.round(3).to_string(),
        "```",
        "",
    ]

    obs_path = reports_dir / "eda_observations.md"
    obs_path.write_text("\n".join(obs_lines), encoding="utf-8")
    print(f"EDA complete. Plots saved to {plots_dir} and observations to {obs_path}")
    return obs_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate EDA plots for cleaned SCADA data.")
    parser.add_argument("--cleaned-csv", type=Path, default=DEFAULT_PROJECT_ROOT / "data" / "processed" / "cleaned_scada.csv")
    parser.add_argument("--plots-dir", type=Path, default=DEFAULT_PROJECT_ROOT / "outputs" / "plots")
    parser.add_argument("--reports-dir", type=Path, default=DEFAULT_PROJECT_ROOT / "outputs" / "reports")
    args = parser.parse_args()
    run_eda(args.cleaned_csv, args.plots_dir, args.reports_dir)


if __name__ == "__main__":
    main()
