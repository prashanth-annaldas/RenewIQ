# RenewAI – Wind Turbine SCADA Data Preprocessing

Reproducible Python data preprocessing, exploratory analysis, causal feature engineering, and data validation pipeline for **RenewAI – Renewable Asset Failure & Maintenance Assistant**.

> **Repository Scope**: Data preprocessing & validation only. Downstream ML model training (Isolation Forest, Z-score, etc.), evaluation, backend APIs, and frontend dashboards are handled separately by the RenewAI ML/application teams.

---

## 1. Dataset Source & Description

- **Source**: [CARE to Compare – Wind Turbine SCADA Data For Early Fault Detection (Zenodo Record 15846963)](https://zenodo.org/records/15846963)
- **Subset Processed**: `Wind Farm A` (onshore wind farm in Portugal, derived from EDP open data + fault logbook).
- **Scale**: `22` semicolon-delimited (`;`) CSV event files covering `5` wind turbines (`asset_id`: `0`, `10`, `11`, `13`, `21`), totaling **`1,196,747` rows × `86` raw columns** at a **10-minute sampling frequency**.
- **Labels Available**:
  - Row-level operational state (`status_type_id`): `0` (Normal Operation), `3` (Service), `4` (Downtime).
  - Event-level ground truth (`event_info.csv`): `12` labeled `anomaly` events (*Transformer failure*, *Hydraulic group*, *Gearbox failure*, *Generator bearing failure*, *Gearbox bearings damaged*) and `10` `normal` events, with `event_start` and `event_end` prediction windows.
- **Note on Raw Data Redistribution**: Raw CSV files (`data/raw/`) and large processed CSV outputs (`data/processed/*.csv`) are excluded via `.gitignore`. Place `CARE_To_Compare.zip` or extracted `Wind Farm A/` inside `data/raw/` to reproduce locally.

---

## 2. Dataset Columns Overview

- **Identifiers & Labels**: `time_stamp`, `asset_id`, `event_id`, `id`, `train_test`, `status_type_id`, `event_label`, `event_description`, `in_event_window`.
- **Wind & Orientation**: `wind_speed_3_{avg,min,max,std}`, `wind_speed_4_avg` (`m/s`), `sensor_1_avg` (wind abs dir, `°`), `sensor_2_avg` (wind rel dir, `°`), `sensor_5_{avg,min,max,std}` (pitch angle, `°`), `sensor_42_avg` (nacelle dir, `°`).
- **Temperatures (`°C`)**: Ambient (`sensor_0_avg`), hub/nacelle/nose cone (`sensor_6_avg`, `sensor_7_avg`, `sensor_43_avg`, `sensor_53_avg`), gearbox HSS bearing & oil (`sensor_11_avg`, `sensor_12_avg`), generator bearings DE/NDE (`sensor_13_avg`, `sensor_14_avg`), stator windings ph 1–3 (`sensor_15..17_avg`), split ring/busbar/IGBTs (`sensor_8..10_avg`, `sensor_19..21_avg`, `sensor_35..37_avg`), HV transformer ph L1–L3 (`sensor_38..40_avg`), hydraulic oil (`sensor_41_avg`).
- **Rotational Speed (`rpm`)**: Generator RPM (`sensor_18_{avg,min,max,std}`), Rotor RPM (`sensor_52_{avg,min,max,std}`).
- **Electrical & Power**: Phase currents (`sensor_23..25_avg`, `A`), voltages (`sensor_32..34_avg`, `V`), grid frequency (`sensor_26_avg`, `Hz`), phase displacement (`sensor_22_avg`), active/reactive power (`power_29_*`, `power_30_*`, `reactive_power_27..28_*`, `sensor_31_avg`), energy counters (`sensor_44..51`).
- **Missing Preferred Sensors**: Vibration/accelerometer sensors and raw OEM alarm code strings are **not present** in `Wind Farm A` (documented in `outputs/reports/dataset_suitability_report.md`).

Full column-by-column metadata (descriptions, units, calculation methods) is documented in `outputs/reports/feature_dictionary.json`.

---

## 3. Preprocessing Workflow

```text
Raw CSVs (data/raw/)
  └─► 1. inspect_dataset.py      ──► dataset_inspection_report.{md,json}, dataset_suitability_report.{md,json}
  └─► 2. clean_data.py           ──► data/processed/cleaned_scada.csv, cleaning_summary.json
  └─► 3. eda.py                  ──► outputs/plots/01..07_*.png, eda_observations.md
  └─► 4. feature_engineering.py  ──► data/processed/feature_engineered_scada.csv, feature_engineering_summary.json
  └─► 5. preprocess.py           ──► train_processed.csv, test_processed.csv, scaler.joblib,
                                     feature_dictionary.json, preprocessing_summary.json,
                                     data_quality_report.md, data_validation_results.json
```

### Cleaning Methods (`src/clean_data.py`)
- Processed each `(asset_id, event_id)` CSV independently to prevent mixing overlapping anonymized 2022–2023 timelines across events of the same turbine.
- Parsed `time_stamp` to `datetime64[ns]`, checked exact duplicates and infinite values, and sorted chronologically per `(asset_id, event_id)`.
- Interpolated only small gaps (`limit <= 3` steps = 30 min) linearly per turbine/event; never blindly zero-filled missing values.
- Dropped `sensor_31_min/max/std` (documented unscaled kVAr mismatch vs normalized `sensor_31_avg`) and farm-wide constant zero columns (`sensor_46`, `sensor_49`).
- Preserved extreme readings (such as `205.0°C` bearing/stator rail spikes) with an audit flag (`has_extreme_physical_flag`).

### Feature Engineering Methods (`src/feature_engineering.py`)
- **Circular angle encoding**: `sin`/`cos` transforms for `sensor_1_avg`, `sensor_2_avg`, `sensor_5_avg`, `sensor_42_avg`.
- **Causal rolling statistics** (strictly backward-looking, per `(asset_id, event_id)`): `1h` (`6` steps) and `6h` (`36` steps) rolling mean & std on wind speed, power, RPMs, and key temperatures.
- **Rates of change**: `10m` (1-step) and `1h` (6-step) causal differences.
- **Thermal differentials & spreads**: Component temperatures minus ambient (`sensor_0_avg`), `gearbox_bearing_minus_oil`, `gen_bearing_de_nde_diff`, stator & HV transformer 3-phase thermal spreads.
- **Expected power curve residual**: Empirical 0.5 m/s median wind-power curve fitted **strictly on 80% training Normal Operation (`status_type_id == 0`) rows**.
- **Cross-sensor relationships**: Anemometer discrepancy, active-to-possible power ratio, drivetrain RPM ratio, and 3-phase current/voltage imbalance std.

---

## 4. Tools & Libraries

- Python `3.10+`
- `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`, `joblib`

---

## 5. Installation & Execution

```bash
git clone <your-repo-url>
cd renewai-scada-preprocessing
pip install -r requirements.txt
```

Place `CARE_To_Compare.zip` (or extracted `Wind Farm A/`) inside `data/raw/`, then run:

### End-to-End Pipeline (Recommended)
```bash
python src/preprocess.py --run-all
```

### Individual Steps
```bash
python src/inspect_dataset.py
python src/clean_data.py
python src/eda.py
python src/feature_engineering.py
python src/preprocess.py
```

---

## 6. Generated Output Files & Using Them Downstream (For ML Teammates)

### Key Deliverables
- `data/processed/cleaned_scada.csv`: Cleaned, sorted 10-min SCADA telemetry (`1,196,747` rows).
- `data/processed/feature_engineered_scada.csv`: Full cleaned + engineered dataset retaining `time_stamp`, `asset_id`, `event_id`, all original useful sensors, engineered features, and labels (`status_type_id`, `event_label`, `in_event_window`).
- `data/processed/train_processed.csv`: Chronological first 80% per event filtered to **Normal Operation (`status_type_id == 0`)**, `StandardScaler`-normalized on selected non-redundant features.
- `data/processed/test_processed.csv`: Chronological last 20% per event across **all operational statuses** (containing all 22 prediction event windows), transformed using the training-fitted `StandardScaler`.
- `data/processed/scaler.joblib`: Fitted `StandardScaler`, `selected_features` list, and training medians.
- `outputs/reports/feature_dictionary.json`: Metadata, units, and calculation methods for every column.
- `outputs/reports/preprocessing_summary.json`: Split counts, dropped collinear features, and feature selection log.
- `outputs/reports/data_quality_report.md`: Empirical validation audit results and dataset caveats.

### Quick Snippet for ML Teammates (e.g., Isolation Forest / Z-Score)
```python
import json
import pandas as pd

features = json.loads(open("outputs/reports/selected_features.json").read())
train_df = pd.read_csv("data/processed/train_processed.csv")
test_df = pd.read_csv("data/processed/test_processed.csv")

X_train = train_df[features]   # Normal Operation (status_type_id == 0), scaled
X_test = test_df[features]     # All statuses, scaled with train-fitted StandardScaler

# Evaluation tip: evaluate per event_id on prediction windows (test_df["in_event_window"] == 1)
# or use Leave-One-Turbine-Out (asset_id) to avoid cross-event historical overlap.
```
