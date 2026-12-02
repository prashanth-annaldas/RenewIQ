# RenewAI – Mandatory Dataset Suitability Assessment Report

## Wind Farm A

- **Suitable for Isolation Forest**: **True** — SUITABLE – Meets all Essential requirements, 9/9 Recommended/core SCADA signals, and provides verified event-level fault ground truth; lacks only raw vibration sensors and granular OEM alarm code logs.
- **Number of Turbines**: 5 (`0, 10, 11, 13, 21`)
- **Total Rows × Columns**: 1,196,747 × 86
- **Time Coverage (Anonymized)**: `2022-01-01 00:00:00` to `2023-11-20 00:40:00`
  - *Note*: Timestamps are anonymized per event file (each ~1 year train + ~2 weeks prediction, shifted to start in 2022), so event files must be processed independently per event_id.
- **Sampling Frequency**: 0 days 00:10:00
- **Missing Data Percentage**: 0.000039% across all cells (40 missing cells total)
- **Confirmed Fault Labels Exist**: **True** (12 anomaly events, 10 normal events; fault types: Gearbox bearings damaged, Gearbox failure, Generator bearing failure, Hydraulic group, Transformer failure)
- **Missing Preferred Columns**: Vibration measurements

### Preferred Column Classification & Availability
| Preferred Column | Group | Status | Matched Dataset Columns |
|---|---|---|---|
| Timestamp | Essential | Available | `time_stamp` |
| Turbine ID | Recommended | Available | `asset_id` |
| Wind speed | Recommended | Available | `wind_speed_3_avg`, `wind_speed_3_max`, `wind_speed_3_min`, `wind_speed_3_std`, `wind_speed_4_avg` |
| Active power | Recommended | Available | `power_29_avg`, `power_29_max`, `power_29_min`, `power_29_std`, `power_30_avg`, `power_30_max` (+6 more) |
| Rotor speed | Recommended | Available | `sensor_52_avg`, `sensor_52_max`, `sensor_52_min`, `sensor_52_std` |
| Generator speed | Recommended | Available | `sensor_18_avg`, `sensor_18_max`, `sensor_18_min`, `sensor_18_std` |
| Gearbox temperature | Recommended | Available | `sensor_11_avg`, `sensor_12_avg` |
| Generator temperature | Recommended | Available | `sensor_13_avg`, `sensor_14_avg`, `sensor_15_avg`, `sensor_16_avg`, `sensor_17_avg` |
| Bearing temperature | Recommended | Available | `sensor_11_avg`, `sensor_13_avg`, `sensor_14_avg` |
| Vibration measurements | Optional | Missing (Unavailable) | — |
| Fault labels or alarm codes | Optional | Partially Available (Status & Event Fault Labels; No Raw OEM Alarm Codes) | `status_type_id` |

### Gaps, Impact & Technically Justified Alternatives
- **Vibration measurements** (Missing (Unavailable)):
  - *Affected RenewAI features*: High-frequency mechanical vibration diagnostics (rotor/shaft imbalance, early gear tooth impact, high-frequency bearing spalling alerts) cannot be computed directly.
  - *Technically justified alternative*: Use documented gearbox/generator bearing temperature sensors (sensor_11_avg, sensor_12_avg, sensor_13_avg, sensor_14_avg), stator temperatures, and 10-min RPM variability (sensor_18_std, sensor_52_std) as thermal/kinematic drivetrain health proxies.
- **Fault labels or alarm codes** (Partially Available (Status & Event Fault Labels; No Raw OEM Alarm Codes)):
  - *Affected RenewAI features*: Granular OEM SCADA alarm code strings/IDs are unavailable, limiting alarm-code text clustering or alarm-sequence mining.
  - *Technically justified alternative*: Use documented row-level status_type_id (0=Normal, 3=Service, 4=Downtime) together with event_info.csv (12 labeled anomaly events with root-cause descriptions and 10 normal events) for unsupervised validation and fault-window evaluation.

### Full List of Available Columns
`time_stamp`, `asset_id`, `id`, `train_test`, `status_type_id`, `sensor_0_avg`, `sensor_1_avg`, `sensor_2_avg`, `wind_speed_3_avg`, `wind_speed_4_avg`, `wind_speed_3_max`, `wind_speed_3_min`, `wind_speed_3_std`, `sensor_5_avg`, `sensor_5_max`, `sensor_5_min`, `sensor_5_std`, `sensor_6_avg`, `sensor_7_avg`, `sensor_8_avg`, `sensor_9_avg`, `sensor_10_avg`, `sensor_11_avg`, `sensor_12_avg`, `sensor_13_avg`, `sensor_14_avg`, `sensor_15_avg`, `sensor_16_avg`, `sensor_17_avg`, `sensor_18_avg`, `sensor_18_max`, `sensor_18_min`, `sensor_18_std`, `sensor_19_avg`, `sensor_20_avg`, `sensor_21_avg`, `sensor_22_avg`, `sensor_23_avg`, `sensor_24_avg`, `sensor_25_avg`, `sensor_26_avg`, `reactive_power_27_avg`, `reactive_power_27_max`, `reactive_power_27_min`, `reactive_power_27_std`, `reactive_power_28_avg`, `reactive_power_28_max`, `reactive_power_28_min`, `reactive_power_28_std`, `power_29_avg`, `power_29_max`, `power_29_min`, `power_29_std`, `power_30_avg`, `power_30_max`, `power_30_min`, `power_30_std`, `sensor_31_avg`, `sensor_31_max`, `sensor_31_min`, `sensor_31_std`, `sensor_32_avg`, `sensor_33_avg`, `sensor_34_avg`, `sensor_35_avg`, `sensor_36_avg`, `sensor_37_avg`, `sensor_38_avg`, `sensor_39_avg`, `sensor_40_avg`, `sensor_41_avg`, `sensor_42_avg`, `sensor_43_avg`, `sensor_44`, `sensor_45`, `sensor_46`, `sensor_47`, `sensor_48`, `sensor_49`, `sensor_50`, `sensor_51`, `sensor_52_avg`, `sensor_52_max`, `sensor_52_min`, `sensor_52_std`, `sensor_53_avg`
