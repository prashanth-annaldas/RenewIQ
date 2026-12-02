# RenewAI – Phase 1 Dataset Inspection Report

**Source**: Zenodo Record 15846963 (`CARE_To_Compare` – Wind Turbine SCADA Data For Early Fault Detection)

## Wind Farm A

### 1. High-Level Inventory
- **Format**: CSV (semicolon-delimited ';')
- **Number of Event CSV Files**: 22
- **Total Rows Across Files**: 1,196,747
- **Columns per File**: 86 (Schema identical across all files: `True`)
- **Turbine Identifiers (`asset_id`)**: 0, 10, 11, 13, 21
- **Modal Sampling Frequency**: 0 days 00:10:00
- **Exact Duplicate Rows**: 0
- **Invalid Timestamps**: 0
- **Duplicate Timestamps Within Single Event Files**: 0
- **Files with Non-Monotonic Timestamps**: None
- **Columns with Infinite Values**: None
- **Columns Constant Across All Files**: ['asset_id', 'sensor_46', 'sensor_49']

### 2. Turbine Breakdown
| `asset_id` | Event Files | Total Rows |
|---|---|---|
| `0` | 0.csv, 24.csv, 26.csv, 71.csv, 73.csv | 272,477 |
| `10` | 3.csv, 10.csv, 17.csv, 40.csv, 42.csv | 274,213 |
| `11` | 25.csv, 68.csv, 69.csv, 92.csv | 217,950 |
| `13` | 14.csv, 38.csv, 45.csv, 84.csv | 216,543 |
| `21` | 13.csv, 22.csv, 51.csv, 72.csv | 215,564 |

### 3. Operational Status & Split Distribution
- **`train_test` split**: `train`: 1,146,154, `prediction`: 50,593
- **`status_type_id` counts**: `0`: 1,053,736, `3`: 23,689, `4`: 119,322
  - `0`: Normal Operation | `1`: Derated Operation | `2`: Idling | `3`: Service | `4`: Downtime | `5`: Other

### 4. Missing Values Summary
| Column | Total Missing | % of Total Rows |
|---|---|---|
| `sensor_14_avg` | 20 | 0.0017% |
| `sensor_22_avg` | 20 | 0.0017% |

### 5. Documented Min/Max/Std Plausibility Issues Detected
| Sensor Base | Std > Popoviciu Bound (Issue 1) | Min > Avg (Issue 2) | Max < Avg (Issue 3) | All Zero Files (Issue 4) |
|---|---|---|---|---|
| `power_30` | 32 | 0 | 0 | 0 |
| `reactive_power_28` | 6 | 0 | 0 | 0 |
| `sensor_31` | 65 | 1,254 | 955,839 | 0 |
| `sensor_52` | 94 | 0 | 0 | 0 |
| `wind_speed_3` | 25 | 0 | 0 | 0 |

### 6. Event Labels & Fault Logbook (`event_info.csv`)
| `asset` | `event_id` | `event_label` | `event_start` | `event_end` | `event_description` |
|---|---|---|---|---|---|
| `11` | `68` | **anomaly** | 2023-07-28 13:20:00 | 2023-08-11 13:10:00 | Transformer failure |
| `21` | `22` | **anomaly** | 2023-08-12 09:50:00 | 2023-08-19 10:00:00 | Hydraulic group |
| `21` | `72` | **anomaly** | 2023-10-10 08:40:00 | 2023-10-17 08:40:00 | Gearbox failure |
| `0` | `73` | **anomaly** | 2023-06-10 11:40:00 | 2023-06-17 11:40:00 | Hydraulic group |
| `0` | `0` | **anomaly** | 2023-08-06 06:10:00 | 2023-08-20 06:10:00 | Generator bearing failure |
| `0` | `26` | **anomaly** | 2023-10-12 10:20:00 | 2023-10-19 10:20:00 | Hydraulic group |
| `10` | `40` | **anomaly** | 2022-12-26 00:00:00 | 2023-01-26 13:00:00 | Generator bearing failure |
| `10` | `42` | **anomaly** | 2023-09-09 15:50:00 | 2023-09-16 15:50:00 | Hydraulic group |
| `10` | `10` | **anomaly** | 2023-10-11 08:40:00 | 2023-10-18 08:40:00 | Gearbox failure |
| `13` | `45` | **anomaly** | 2023-04-19 18:10:00 | 2023-04-26 18:10:00 | Hydraulic group |
| `13` | `84` | **anomaly** | 2023-09-05 15:30:00 | 2023-09-12 15:30:00 | Hydraulic group |
| `11` | `25` | **normal** | 2023-05-23 06:50:00 | 2023-06-05 02:30:00 | — |
| `11` | `69` | **normal** | 2023-09-04 00:50:00 | 2023-09-18 00:50:00 | — |
| `21` | `13` | **normal** | 2023-05-03 13:20:00 | 2023-05-24 10:20:00 | — |
| `0` | `24` | **normal** | 2023-04-27 15:00:00 | 2023-05-11 11:20:00 | — |
| `10` | `3` | **normal** | 2023-04-27 03:00:00 | 2023-05-18 01:10:00 | — |
| `10` | `17` | **normal** | 2023-11-02 15:20:00 | 2023-11-16 00:40:00 | — |
| `13` | `38` | **normal** | 2023-07-01 15:40:00 | 2023-07-15 07:40:00 | — |
| `0` | `71` | **normal** | 2023-01-02 00:00:00 | 2023-01-16 00:00:00 | — |
| `13` | `14` | **normal** | 2023-03-05 14:00:00 | 2023-03-12 18:40:00 | — |
| `11` | `92` | **normal** | 2023-04-05 02:30:00 | 2023-04-14 10:00:00 | — |
| `21` | `51` | **anomaly** | 2023-10-06 01:30:00 | 2023-10-17 16:10:00 | Gearbox bearings damaged |

### 7. Documented Sensor Catalog (`feature_description.csv`)
| `sensor_name` | Statistics | Description | Unit | Angle | Counter |
|---|---|---|---|---|---|
| `sensor_0` | average | Ambient temperature | �C | False | False |
| `sensor_1` | average | Wind absolute direction | � | True | False |
| `sensor_2` | average | Wind relative direction | � | True | False |
| `wind_speed_3` | maximum,minimum,average,std_dev | Windspeed | m/s | False | False |
| `wind_speed_4` | average | Estimated windspeed | m/s | False | False |
| `sensor_5` | maximum,minimum,std_dev,average | Pitch angle | � | True | False |
| `sensor_6` | average | Temperature in the hub controller | �C | False | False |
| `sensor_7` | average | Temperature in the top nacelle controller | �C | False | False |
| `sensor_8` | average | Temperature in the choke coils on the VCS-section | �C | False | False |
| `sensor_9` | average | Temperature on the VCP-board | �C | False | False |
| `sensor_10` | average | Temperature in the VCS cooling water | �C | False | False |
| `sensor_11` | average | Temperature in gearbox bearing on high speed shaft | �C | False | False |
| `sensor_12` | average | Temperature oil in gearbox | �C | False | False |
| `sensor_13` | average | Temperature in generator bearing 2 (Drive End) | �C | False | False |
| `sensor_14` | average | Temperature in generator bearing 1 (Non-Drive End) | �C | False | False |
| `sensor_15` | average | Temperature inside generator in stator windings phase 1 | �C | False | False |
| `sensor_16` | average | Temperature inside generator in stator windings phase 2 | �C | False | False |
| `sensor_17` | average | Temperature inside generator in stator windings phase 3 | �C | False | False |
| `sensor_18` | maximum,minimum,average,std_dev | Generator rpm in latest period | rpm | False | False |
| `sensor_19` | average | Temperature in the split ring chamber | �C | False | False |
| `sensor_20` | average | Temperature in the busbar section | �C | False | False |
| `sensor_21` | average | Temperature measured by the IGBT-driver on the grid side inverter | �C | False | False |
| `sensor_22` | average | Actual phase displacement | dimensionless | False | False |
| `sensor_23` | average | Averaged current in phase 1 | A | False | False |
| `sensor_24` | average | Averaged current in phase 2 | A | False | False |
| `sensor_25` | average | Averaged current in phase 3 | A | False | False |
| `sensor_26` | average | Grid frequency | Hz | False | False |
| `reactive_power_27` | average,maximum,minimum,std_dev | Possible grid capacitive reactive power | kVAr | False | False |
| `reactive_power_28` | average,maximum,minimum,std_dev | Possible grid inductive reactive power | kVAr | False | False |
| `power_29` | maximum,std_dev,average,minimum | Possible grid active power | kW | False | False |
| `power_30` | maximum,std_dev,minimum,average | Grid power | kW | False | False |
| `sensor_31` | average,maximum,minimum,std_dev | Grid reactive power | kVAr | False | False |
| `sensor_32` | average | Averaged voltage in phase 1 | V | False | False |
| `sensor_33` | average | Averaged voltage in phase 2 | V | False | False |
| `sensor_34` | average | Averaged voltage in phase 3 | V | False | False |
| `sensor_35` | average | Temperature measured by the IGBT-driver on the rotor side inverter phase1 | �C | False | False |
| `sensor_36` | average | Temperature measured by the IGBT-driver on the rotor side inverter phase2 | �C | False | False |
| `sensor_37` | average | Temperature measured by the IGBT-driver on the rotor side inverter phase3 | �C | False | False |
| `sensor_38` | average | Temperature in HV transformer phase L1 | �C | False | False |
| `sensor_39` | average | Temperature in HV transformer phase L2 | �C | False | False |
| `sensor_40` | average | Temperature in HV transformer phase L3 | �C | False | False |
| `sensor_41` | average | Temperature oil in hydraulic group | �C | False | False |
| `sensor_42` | average | Nacelle direction | � | True | False |
| `sensor_43` | average | Nacelle temperature | �C | False | False |
| `sensor_44` | average | Active power - generator disconnected | Wh | False | False |
| `sensor_45` | average | Active power - generator connected in delta | Wh | False | False |
| `sensor_46` | average | Active power - generator connected in star | Wh | False | False |
| `sensor_47` | average | Reactive power - generator disconnected | VArh | False | False |
| `sensor_48` | average | Reactive power - generator connected in delta | VArh | False | False |
| `sensor_49` | average | Reactive power - generator connected in star | VArh | False | False |
| `sensor_50` | average | Total active power | Wh | False | False |
| `sensor_51` | average | Total reactive power | VArh | False | False |
| `sensor_52` | minimum,average,std_dev,maximum | Rotor rpm | rpm | False | False |
| `sensor_53` | average | Temperature in the nose cone | �C | False | False |

### 8. Per-File Summary
| File | `asset_id` | Rows | Missing Cells | Exact Dups | Timestamp Range | Gaps > 10min |
|---|---|---|---|---|---|---|
| `0.csv` | `0` | 54,986 | 2 | 0 | 2022-08-04 06:10:00 -> 2023-08-24 06:10:00 | 18 |
| `3.csv` | `10` | 55,487 | 4 | 0 | 2022-04-27 03:00:00 -> 2023-05-20 01:10:00 | 41 |
| `10.csv` | `10` | 53,592 | 6 | 0 | 2022-10-09 08:40:00 -> 2023-10-18 08:40:00 | 31 |
| `13.csv` | `21` | 54,010 | 0 | 0 | 2022-04-30 13:20:00 -> 2023-05-25 10:20:00 | 34 |
| `14.csv` | `13` | 54,197 | 0 | 0 | 2022-03-03 14:00:00 -> 2023-03-16 18:40:00 | 15 |
| `17.csv` | `10` | 55,090 | 6 | 0 | 2022-10-31 15:20:00 -> 2023-11-20 00:40:00 | 29 |
| `22.csv` | `21` | 53,036 | 2 | 0 | 2022-08-12 09:50:00 -> 2023-08-20 09:50:00 | 24 |
| `24.csv` | `0` | 55,003 | 0 | 0 | 2022-04-24 15:00:00 -> 2023-05-13 11:20:00 | 11 |
| `25.csv` | `11` | 54,712 | 0 | 0 | 2022-05-23 06:50:00 -> 2023-06-09 02:30:00 | 12 |
| `26.csv` | `0` | 53,702 | 2 | 0 | 2022-10-12 10:20:00 -> 2023-10-22 10:20:00 | 19 |
| `38.csv` | `13` | 54,835 | 0 | 0 | 2022-06-28 15:40:00 -> 2023-07-17 07:40:00 | 15 |
| `40.csv` | `10` | 56,158 | 4 | 0 | 2022-01-01 00:00:00 -> 2023-01-28 13:00:00 | 41 |
| `42.csv` | `10` | 53,886 | 6 | 0 | 2022-09-09 15:50:00 -> 2023-09-20 15:50:00 | 31 |
| `45.csv` | `13` | 53,739 | 0 | 0 | 2022-04-16 18:10:00 -> 2023-04-26 18:10:00 | 14 |
| `51.csv` | `21` | 54,436 | 2 | 0 | 2022-10-04 01:30:00 -> 2023-10-20 16:10:00 | 25 |
| `68.csv` | `11` | 54,358 | 0 | 0 | 2022-07-28 13:20:00 -> 2023-08-13 13:20:00 | 15 |
| `69.csv` | `11` | 54,813 | 2 | 0 | 2022-09-03 00:50:00 -> 2023-09-21 00:50:00 | 14 |
| `71.csv` | `0` | 54,744 | 0 | 0 | 2022-01-01 00:00:00 -> 2023-01-18 00:00:00 | 10 |
| `72.csv` | `21` | 54,082 | 2 | 0 | 2022-10-07 08:40:00 -> 2023-10-21 08:40:00 | 24 |
| `73.csv` | `0` | 54,042 | 0 | 0 | 2022-06-07 11:40:00 -> 2023-06-19 11:40:00 | 10 |
| `84.csv` | `13` | 53,772 | 2 | 0 | 2022-09-03 15:30:00 -> 2023-09-13 15:30:00 | 15 |
| `92.csv` | `11` | 54,067 | 0 | 0 | 2022-04-04 02:30:00 -> 2023-04-16 10:00:00 | 12 |
