# Stressed case: demand x1.4, cost limit d_C = 0.020

MPC: chi 44.686 %, kappa_V 97.79 %, 193 violating h/yr (nonlinear), planning-model share 1.53 %, mean annual V_min 0.9306 pu

| Method | chi (%) | seed std | Δ (pp) | 95% CI | better/dearer/equal (p) | κ_V mean (%) | κ_V min (%) | violating h/yr | V_min (pu) | training |
|---|---|---|---|---|---|---|---|---|---|---|
| MPC clone | 44.974 | 0.008 | +0.288 | [+0.166, +0.411] | 0/15/0 (0.00) | 98.87 | 98.49 | 98.8 | 0.9332 | cost nan, max mult nan |
| FP-PPO | 44.969 | 0.007 | +0.283 | [+0.161, +0.405] | 0/15/0 (0.00) | 98.86 | 98.36 | 99.6 | 0.9333 | cost 1.88, max mult 0.00 |
| PD-PPO | 44.969 | 0.007 | +0.283 | [+0.161, +0.405] | 0/15/0 (0.00) | 98.86 | 98.36 | 99.6 | 0.9333 | cost 1.88, max mult 0.00 |
| FOCOPS | 44.966 | 0.011 | +0.280 | [+0.158, +0.402] | 0/15/0 (0.00) | 98.91 | 98.53 | 95.9 | 0.9331 | cost 1.88, max mult 0.00 |
| CPO | 44.973 | 0.007 | +0.287 | [+0.165, +0.410] | 0/15/0 (0.00) | 98.87 | 98.49 | 98.8 | 0.9332 | cost 1.88, max mult 0.58 |
| MPC-CPO (CPO) | 44.676 | 0.013 | -0.010 | [-0.016, -0.005] | 14/1/10 (0.00) | 97.78 | 97.11 | 194.8 | 0.9308 | share 0.0123, eps>d 2 % |
| MPC-CPO (PPO, unconstrained) | 44.677 | 0.020 | -0.009 | [-0.013, -0.005] | 5/0/20 (0.06) | 97.76 | 96.99 | 196.3 | 0.9308 | share 0.0137, eps>d 5 % |
| MPC-CPO (CPO, d_C = 0.01) | 44.679 | 0.009 | -0.007 | [-0.011, -0.003] | 14/1/10 (0.00) | 97.78 | 97.15 | 194.6 | 0.9307 | share 0.0118, eps>d 68 % |
| MPC-CPO (CPO, constraint-aware selection) | 44.676 | 0.013 | -0.010 | [-0.016, -0.005] | 14/1/10 (0.00) | 97.78 | 97.11 | 194.8 | 0.9308 | share 0.0123, eps>d 2 % |
| MPC-CPO (CPO, d_C = 0.01, constraint-aware selection) | 44.838 | 0.053 | +0.152 | [+0.052, +0.268] | 0/25/0 (0.00) | 99.29 | 98.65 | 62.2 | 0.9344 | share 0.0118, eps>d 68 % |

MPC-CPO (CPO): selected seed 2 (episode 5), Δ -0.027 pp [-0.040, -0.016], cheaper in 5 of 5 years, 201.2 violating h/yr; validation {0: 39.03, 1: 39.03, 2: 38.981, 3: 39.016, 4: 39.028}; validation share {0: nan, 1: nan, 2: nan, 3: nan, 4: nan}; kept episodes {0: 0, 1: 0, 2: 5, 3: 10, 4: 5}

MPC-CPO (PPO, unconstrained): selected seed 2 (episode 60), Δ -0.045 pp [-0.066, -0.027], cheaper in 5 of 5 years, 207.8 violating h/yr; validation {0: 39.03, 1: 39.03, 2: 38.949, 3: 39.03, 4: 39.03}; validation share {0: nan, 1: nan, 2: nan, 3: nan, 4: nan}; kept episodes {0: 0, 1: 0, 2: 60, 3: 0, 4: 0}

MPC-CPO (CPO, d_C = 0.01): selected seed 2 (episode 5), Δ -0.021 pp [-0.032, -0.011], cheaper in 5 of 5 years, 195.8 violating h/yr; validation {0: 39.03, 1: 39.03, 2: 38.996, 3: 39.021, 4: 39.027}; validation share {0: nan, 1: nan, 2: nan, 3: nan, 4: nan}; kept episodes {0: 0, 1: 0, 2: 5, 3: 5, 4: 5}

MPC-CPO (CPO, constraint-aware selection): selected seed 2 (episode 5), Δ -0.027 pp [-0.040, -0.016], cheaper in 5 of 5 years, 201.2 violating h/yr; validation {0: 39.03, 1: 39.03, 2: 38.981, 3: 39.016, 4: 39.028}; validation share {0: 0.0192, 1: 0.0192, 2: 0.0191, 3: 0.0194, 4: 0.0196}; kept episodes {0: 0, 1: 0, 2: 5, 3: 10, 4: 5}

MPC-CPO (CPO, d_C = 0.01, constraint-aware selection): selected seed 2 (episode 35), Δ +0.107 pp [-0.002, +0.229], cheaper in 0 of 5 years, 67.0 violating h/yr; validation {0: 39.223, 1: 39.179, 2: 39.138, 3: 39.27, 4: 39.182}; validation share {0: 0.0072, 1: 0.0098, 2: 0.0089, 3: 0.0082, 4: 0.0096}; kept episodes {0: 5, 1: 60, 2: 35, 3: 60, 4: 40}
