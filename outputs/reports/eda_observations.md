# RenewAI – Phase 3 Exploratory Data Analysis (EDA) Observations

All charts are saved under `outputs/plots/`.

## Key Plain-Language Findings
1. **Very Clean Signal Completeness (`01_missing_values.png`)**: Across nearly 1.20 million rows, only **40 missing cells** existed before cleaning (in `sensor_14_avg` and `sensor_22_avg`), and all **40** small gaps were cleanly linearly interpolated per turbine/event (**0** remaining).
2. **Clear Power-Curve Physics (`03_wind_speed_vs_power_curve.png`)**: During Normal Operation (`status_type_id = 0`), Grid Power follows the classic S-shaped wind turbine power curve (cut-in around ~3–4 m/s, rated plateau above ~12–14 m/s). During `Service (3)` and `Downtime (4)`, power drops to ~0 even at high wind speeds—showing why training a baseline model only on `status_type_id == 0` avoids learning stopped/curtailed states as normal.
3. **Strong Physical Correlations (`05_sensor_correlation_heatmap.png`)**: Wind speed correlates strongly with Grid Power (`r = 0.90`), and Rotor RPM correlates nearly 1:1 with Generator RPM (`r = 1.00`). Gearbox oil, generator bearing, and stator temperatures form coherent thermal clusters, meaning sudden divergence in one bearing relative to others is a strong anomaly cue.
4. **Preserved Extreme Thermal Readings (`04_temperature_trends.png`, `06_sensor_distributions_boxplots.png`)**: Most bearing and stator temperatures stay between 20°C and 95°C, but **4,581 rows** contain flagged extreme readings (including `205.0°C` spikes in generator bearings/stator windings). These were intentionally **preserved** because they appear in fault windows (such as Event 40 Generator Bearing Failure).
5. **Turbine-Wise Consistency (`07_turbine_wise_comparison.png`)**: All 5 turbines (`0, 10, 11, 13, 21`) operate over similar wind/power regimes, though downtime/service proportions and thermal baselines differ slightly by turbine—confirming that rolling features should be computed strictly per `(asset_id, event_id)` without mixing turbines.

## Turbine Median/Max Summary

```
         wind_speed_3_avg              power_30_avg               sensor_52_avg              sensor_12_avg               sensor_13_avg               
                   median   mean   max       median   mean    max        median   mean   max        median    mean   max        median    mean    max
asset_id                                                                                                                                             
0                     5.6  6.430  25.5        0.114  0.283  0.976          11.4  9.416  14.9          50.0  48.265  61.0          43.0  45.898  205.0
10                    5.4  6.046  22.4        0.102  0.254  0.976          11.3  9.155  14.9          48.0  45.841  61.0          40.0  41.542  205.0
11                    5.4  6.184  24.8        0.105  0.265  0.976          11.4  9.225  14.9          49.0  47.371  60.0          42.0  44.576   87.0
13                    5.5  6.100  21.8        0.138  0.279  0.976          11.6  9.985  14.9          51.0  49.345  65.0          42.0  42.989   79.0
21                    5.4  6.232  26.6        0.114  0.282  0.976          11.3  9.337  14.9          49.0  47.503  61.0          41.0  43.335  205.0
```
