Corrected cost ratio (%) on the exact network, mean of test years [2019, 2020, 2021, 2022, 2023]. MPC-CPO: the policies trained in S3 on the base demand, not retrained. Seed 2 is the one selected on validation.

| Demand profile | demand (GWh/yr) | peak (MW) | peak hour | MPC (%) | MPC-CPO mean (%) | Δ mean (pp) | seed-years better | MPC-CPO seed 2 (%) | Δ seed 2 (pp) | κ_V exact min (%) |
|---|---|---|---|---|---|---|---|---|---|---|
| base (peak 12:00) | 17.5 | 3.18 | 12:00 | 27.157 | 27.126 | -0.030 | 34/50 | 27.071 | -0.086 | 100.00 |
| evening peak (19:00) | 17.5 | 3.07 | 19:00 | 30.084 | 30.030 | -0.054 | 35/50 | 30.007 | -0.077 | 99.99 |
| demand -20 % | 14.0 | 2.54 | 12:00 | 15.741 | 15.634 | -0.106 | 45/50 | 15.533 | -0.207 | 100.00 |
| demand +20 % | 21.0 | 3.82 | 12:00 | 36.727 | 36.721 | -0.006 | 29/50 | 36.666 | -0.061 | 99.93 |
