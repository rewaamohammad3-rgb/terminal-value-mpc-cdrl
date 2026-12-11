Corrected cost ratio (%) on the exact network, test years [2019, 2020, 2021, 2022, 2023]; validation = cost ratio on [2017, 2018] used for selection. Best fixed pair w_H = 2.08, w_B = 2.08. Seasonal pairs (w_H, w_B): Dec-Feb 1.00/3.00; Mar-May 0.69/2.08; Jun-Aug 0.69/3.00; Sep-Nov 2.08/2.08.

| Method | validation (%) | 2019 | 2020 | 2021 | 2022 | 2023 | mean (%) | Δ vs MPC (pp) | Δ cost (k/yr) | κ_V exact (%) |
|---|---|---|---|---|---|---|---|---|---|---|
| MPC, fixed values (w = 1) | 22.357 | 30.091 | 29.943 | 21.606 | 23.258 | 30.884 | 27.157 | --- | --- | 100.00 |
| MPC, optimized fixed values | 22.110 | 30.430 | 30.623 | 21.411 | 23.841 | 31.132 | 27.487 | +0.331 | +5.3 | 100.00 |
| MPC, seasonal values | 21.671 | 29.816 | 29.995 | 20.858 | 23.174 | 30.486 | 26.866 | -0.291 | -4.7 | 100.00 |
| MPC, 48 h horizon | 22.285 | 30.085 | 29.889 | 21.528 | 23.265 | 30.798 | 27.113 | -0.044 | -0.7 | 100.00 |
| MPC-CPO, mean of 10 seeds | 22.288 | 30.067 | 29.938 | 21.562 | 23.225 | 30.839 | 27.126 | -0.030 | -0.5 | 100.00 |
| MPC-CPO, seed 2 (selected on validation) | 22.234 | 29.979 | 29.851 | 21.550 | 23.178 | 30.796 | 27.071 | -0.086 | -1.4 | 100.00 |
