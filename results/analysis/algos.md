# MPC-CPO loop with another CDRL algorithm

Same MPC, seeds (0-4), 60 episodes and checkpoint selection (chi_plan on 2017-2018, every 5
episodes); only the algorithm that sets the two terminal values differs.
Each algorithm uses its library defaults (CPO: trust region 0.01; FP-PPO: lr 3e-4; FOCOPS: lr 1e-4).
Test: chi on the nonlinear DistFlow model, 2019-2023.

MPC: 27.157 %

## Summary

| | CPO | FP-PPO | FOCOPS |
|---|---|---|---|
| Validation, five-seed mean chi_plan (%) | 22.308 | 22.320 | 22.324 |
| Validation, best seed chi_plan (%) | 22.234 | 22.254 | 22.279 |
| Five-seed mean chi (%) | 27.143 | 27.129 | 27.116 |
| Seed std (pp) | 0.046 | 0.055 | 0.042 |
| Mean vs MPC (pp), 95% CI | -0.014 [-0.033, +0.007] | -0.028 [-0.041, -0.016] | -0.041 [-0.055, -0.026] |
| Seed-years better / dearer / equal | 11 / 9 / 5 (p = 0.82) | 14 / 6 / 5 (p = 0.12) | 19 / 5 / 1 (p = 0.01) |
| Validation-selected seed | seed 2 (episode 50) | seed 2 (episode 50) | seed 2 (episode 55) |
| Selected seed: test chi (%) | 27.071 | 27.032 | 27.056 |
| Selected seed vs MPC (pp), 95% CI | -0.086 [-0.117, -0.054] | -0.125 [-0.165, -0.089] | -0.101 [-0.141, -0.065] |
| Selected seed: test years cheaper than MPC | 5 of 5 | 5 of 5 | 5 of 5 |
| Training time per seed (min) | 16.6-18.0 | 11.5-12.1 | 12.1-12.3 |

## Per seed: kept episode, validation chi_plan, test chi

| Seed | CPO | FP-PPO | FOCOPS |
|---|---|---|---|
| 0 | ep 50, 22.266, 27.170 | ep 5, 22.356, 27.163 | ep 30, 22.309, 27.124 |
| 1 | ep 25, 22.330, 27.129 | ep 50, 22.285, 27.138 | ep 50, 22.340, 27.092 |
| 2 | ep 50, 22.234, 27.071 | ep 50, 22.254, 27.032 | ep 55, 22.279, 27.056 |
| 3 | ep 5, 22.351, 27.189 | ep 0, 22.357, 27.157 | ep 15, 22.347, 27.152 |
| 4 | ep 0, 22.357, 27.157 | ep 5, 22.349, 27.153 | ep 50, 22.344, 27.155 |

## Differences between the algorithms (five-seed means, paired days)

| Comparison | Mean (pp) | 95% CI (pp) |
|---|---|---|
| FP-PPO - CPO | -0.014 | [-0.033, +0.003] |
| FOCOPS - CPO | -0.027 | [-0.046, -0.009] |
| FOCOPS - FP-PPO | -0.013 | [-0.020, -0.004] |
