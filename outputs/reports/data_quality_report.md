# RenewAI – Data Quality & Preprocessing Validation Report

## 1. Output Dataset Dimensions & Integrity
| File | Rows | Columns | NaN Cells | Inf Cells |
|---|---|---|---|---|
| `cleaned_scada.csv` | 1,196,747 | 86 | 0 | 0 |
| `feature_engineered_scada.csv` | 1,196,747 | 178 | 0 | 0 |
| `train_processed.csv` | 860,167 | 142 | 0 | 0 |
| `test_processed.csv` | 239,360 | 142 | 0 | 0 |

## 2. Causality, Isolation & Scaling Verification
- **Exact duplicates in `cleaned_scada.csv`**: `0`
- **Non-monotonic `(asset_id, event_id)` timelines**: `0` / 22
- **Within-event chronological split violations (`max(train_ts) >= min(test_ts)`)**: `0` / 22
- **Causal rolling 1h wind speed max abs diff vs reference**: `8.90e-07`
- **Causal 10-min diff max abs diff vs reference**: `0.00e+00` (`0` non-zero boundary rows)
- **`StandardScaler` fitted strictly on Normal Operation (`status_type_id == 0`)**: train statuses = `{'0': 860167}`, max mean diff = `1.14e-05`, max scale diff = `5.98e-07`
- **Collinearity check across 131 selected ML features**: max pairwise `|r| = 0.9780` (threshold `0.98`; core anchors retained: `wind_speed_3_avg, power_30_avg, sensor_52_avg, sensor_12_avg, sensor_13_avg, sensor_14_avg`)

## 3. Per-Turbine Observation Sufficiency
| `asset_id` | Events (Anom/Norm) | Train Normal Rows (`status=0`) | Test Rows (All Statuses) | Test Prediction-Window Rows |
|---|---|---|---|---|
| `0` | 5 (3/2) | 193,798 | 54,498 | 8,042 |
| `10` | 5 (3/2) | 188,361 | 54,845 | 11,427 |
| `11` | 4 (1/3) | 169,468 | 43,592 | 7,220 |
| `13` | 4 (2/2) | 158,223 | 43,310 | 4,874 |
| `21` | 4 (3/1) | 150,317 | 43,115 | 6,694 |

## 4. Forensics of Extreme `205°C` Readings (Preserved, Flagged)
| Sensor | Rows > 150°C | Exact `205.0°C` | Median 10-Min Entry Jump | Status Distribution | Prediction-Window Rows |
|---|---|---|---|---|---|
| `sensor_13_avg` | 975 | 961 | +149.0°C | `{'3': 585, '0': 377, '4': 13}` | 0 |
| `sensor_14_avg` | 3,839 | 3,815 | +166.0°C | `{'4': 2962, '3': 517, '0': 360}` | 589 |
| `sensor_15_avg` | 373 | 369 | +166.0°C | `{'0': 360, '4': 13}` | 0 |
| `sensor_16_avg` | 425 | 365 | +47.0°C | `{'0': 360, '4': 59, '3': 6}` | 0 |
| `sensor_17_avg` | 373 | 365 | +159.0°C | `{'0': 360, '4': 13}` | 0 |
| `sensor_19_avg` | 23 | 21 | +142.5°C | `{'4': 19, '3': 4}` | 0 |

- **Interpretation**: Instantaneous 10-minute jumps of `+142°C` to `+166°C` clamping at `205.0°C` match PT100/RTD open-circuit sensor saturation faults rather than smooth thermal heating. Because they co-occur with Service/Downtime (`status=3/4`) and `589` rows inside Event 40 (*Generator bearing failure*), they are preserved and flagged via `has_extreme_physical_flag`.

## 5. Known Limitation: Cross-Event Same-Turbine Timeline Overlap
Within each individual event CSV, the chronological 80/20 split has **0 leakage** (`max(train_ts) < min(test_ts)`). However, Zenodo's `CARE_To_Compare` benchmark constructed multiple ~1-year event CSVs from overlapping historical slices of the same 5 EDP turbines:

| `asset_id` | Test Rows | Matching Fingerprints in Other Events' Train Split | Overlap % |
|---|---|---|---|
| `0` | 54,498 | 41,546 | 76.23% |
| `10` | 54,845 | 35,447 | 64.63% |
| `11` | 43,592 | 27,400 | 62.86% |
| `13` | 43,310 | 30,284 | 69.92% |
| `21` | 43,115 | 19,902 | 46.16% |

- **Recommendation for ML Teammates**: Evaluate models strictly on `train_test == 'prediction'` (`in_event_window == 1`) per `event_id`, or use **Leave-One-Turbine-Out (`asset_id`)** cross-validation rather than pooling all 22 files into a single global train/test split.
