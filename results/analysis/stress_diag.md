| Method | violating h/yr | share at 04-07 h and 17-18 h | tank (all h) | tank (violating h) | SoC (violating h) | q_H (all h) | q_H (violating h) |
|---|---|---|---|---|---|---|---|
| MPC | 193.4 | 74 % | 0.044 | 0.001 | 0.202 | 0.418 | 0.161 |
| MPC clone | 98.8 | 71 % | 0.157 | 0.012 | 0.202 | 0.481 | 0.316 |
| CPO (direct schedule) | 98.8 | 72 % | 0.157 | 0.012 | 0.202 | 0.481 | 0.316 |
| MPC-CPO (CPO, seed 2) | 201.2 | 73 % | 0.043 | 0.001 | 0.202 | 0.414 | 0.143 |
| MPC-CPO (PPO, seed 2) | 207.8 | 73 % | 0.044 | 0.001 | 0.202 | 0.412 | 0.120 |
| MPC-CPO (CPO, d_C = 0.01, five seeds) | 194.6 | 74 % | 0.044 | 0.001 | 0.202 | 0.416 | 0.155 |
| MPC-CPO (CPO, d_C = 0.01, constraint-aware, five seeds) | 62.2 | 64 % | 0.106 | 0.034 | 0.204 | 0.511 | 0.322 |
