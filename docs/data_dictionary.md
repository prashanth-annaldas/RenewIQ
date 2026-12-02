# RenewIQ — Data Dictionary

## 1. Raw Failure Logbook
Source: `data/raw/failures/Combined-Failure-Logbook-2016-2017.xlsx` (`Sheet1`, 28 rows, 0 nulls).

| Raw Column | Type | Description |
| :--- | :--- | :--- |
| `Turbine_ID` | string | Wind turbine identifier (`T01`, `T06`, `T07`, `T09`, `T11`) |
| `Component` | string | Raw component label (`HYDRAULIC_GROUP`, `GENERATOR`, `GENERATOR_BEARING`, `GEARBOX`, `TRANSFORMER`) |
| `Timestamp` | datetime | Failure event timestamp (parsed to UTC ISO-8601) |
| `Remarks` | string | Free-text maintenance/failure description |

## 2. Formatted Failure Events (`data/processed/failure_label_audit.csv`)

| Column | Type | Description |
| :--- | :--- | :--- |
| `event_id` | string | Deterministic chronological ID (`FAIL-001` .. `FAIL-028`) |
| `turbine_id` | string | Uppercased turbine ID (`T01`, `T06`, `T07`, `T09`, `T11`) |
| `timestamp` | datetime (UTC) | Parsed UTC timestamp, sorted ascending |
| `component` | string | Canonical 4-class component (`hydraulic`, `generator`, `gearbox`, `transformer`) |
| `component_raw` | string | Original uppercased component label from logbook |
| `remarks` | string | Cleaned remarks string |
| `source_sheet` | string | Workbook sheet name (`Sheet1`) |

## 3. Component Label Mapping (`COMPONENT_MAP`)
| `component_raw` | Count | Canonical `component` | Canonical Count |
| :--- | :---: | :--- | :---: |
| `HYDRAULIC_GROUP` | 8 | `hydraulic` | 8 |
| `GENERATOR` | 7 | `generator` | 13 |
| `GENERATOR_BEARING` | 6 | `generator` | — |
| `GEARBOX` | 4 | `gearbox` | 4 |
| `TRANSFORMER` | 3 | `transformer` | 3 |

## 4. Known Data Nuances
- **Turbine count:** 5 turbines appear in the failure logbook (`T06`: 8, `T07`: 7, `T09`: 7, `T11`: 4, `T01`: 2).
- **Close-in-time events:** `T07` has `GENERATOR_BEARING` (`2017-08-20 06:08:00+00:00`) and `GENERATOR` (`2017-08-21 14:47:00+00:00`) ~32.6 hours apart; chronological splits must keep correlated windows together with an embargo >= lookback.
- **Sensor vs. mechanical remarks:** Two entries describe sensor faults (`FAIL-003` replaced sensor, `FAIL-008` temperature sensor failure) and are preserved as-is without altering raw labels.
- **SCADA & Alarms:** `data/scada/` and `data/alarms/` are currently empty; SCADA schema will be added once raw telemetry files are provided.
