# terminal-value-mpc-cdrl

Code and results for the paper

> **Learning Terminal Storage Values for Model Predictive Control of a Hydrogen–Battery Microgrid**

A day-ahead MPC schedules a grid-connected PV–wind–battery–hydrogen plant on the IEEE 33-bus
feeder under a time-of-use tariff. In MPC-CPO, a CPO agent sets the MPC's end-of-day values of
stored hydrogen and battery energy once a day. It is compared with the MPC and with four
constrained DRL policies (FP-PPO, PD-PPO, FOCOPS, CPO) that learn the schedule directly.
Training years 2005–2016, validation 2017–2018, test 2019–2023.

## Layout

```
code/
  config.py                  plant, tariff and training settings (one file for every stage)
  run.py                     job runner used by S1 and S2
  S0_sizing_screen.py        PV/wind sizing and siting screen against the voltage limits
  S1_mpc.py                  MPC on the test years, scored on the nonlinear DistFlow model
  S2_case1_drl.py            Case 1: MPC clone and the four CDRL policies (3 seeds)
  S3_case2_mpc_cpo.py        Case 2: MPC-CPO (5 seeds)
  S4_results.py              summary tables
  S5_figures.py              paper figures and tables
  S6_demand_sensitivity.py   evening peak and ±20 % demand
  train_forecaster.py        residual LSTM forecaster
  lib/                       planner, real-time layer, tariff, training stages
  mpc_drl_targets/           MPC-CPO environment and training loop
  analysis/                  daily costs and bootstrap confidence intervals
data/weather/                PVGIS hourly weather, Hurghada, Egypt, 2005–2023
results/                     output of the runs reported in the paper
```

## Running

Python 3.12, `pip install -r code/requirements.txt`, then from `code/`:

```
python S1_mpc.py
python S2_case1_drl.py --workers 8
python S3_case2_mpc_cpo.py --workers 5
python S5_figures.py
python S6_demand_sensitivity.py
python analysis/bootstrap_ci.py
```

Results are written to `code/runs/<RUN_NAME>/`. `python run.py --quick` runs a two-week smoke
test of S1 and S2. S3 takes about 17 min per seed and S2 about 10–18 min per method and seed.

The scripts call a core simulation package (plant model, SOCP planner, real-time dispatch, DRL
agents and the nonlinear DistFlow model). It is not part of this repository and is available from
the corresponding author on reasonable request. `lib/build_tree.py` sets it up from a folder named
`pipeline_codes_20261113` placed next to `code/`.

## Results

`results/` has the same structure as `code/runs/<RUN_NAME>/`:

| Folder / file | Contents |
|---|---|
| `config_used.py` | settings of the run |
| `mpc/` | MPC indicators per test year |
| `drl/` | test results (`result_*.json`), training histories and trained weights (`*.pt`) |
| `values/` | check that MPC-CPO with a zero action reproduces the MPC |
| `tables/`, `figures/` | output of `S5_figures.py` |
| `stats/` | confidence intervals of the differences from the MPC |
| `sensitivity/` | demand sensitivity |
| `logs/` | training and run logs |

The hourly traces and network files (`.npz`, about 600 MB) are not included; they are needed to
redraw the hourly figures and to recompute the daily comparisons and confidence intervals, and
are available on request. The logs
were written under the internal run name `v8`.

| Paper | File |
|---|---|
| Table 2 | `results/tables/T1_plant_tariff.md` |
| Table 4 | `results/drl/history_*.json`, `results/logs/` |
| Table 5, Figure 6 | `results/tables/T2_main_results.md`, `results/stats/bootstrap_ci.md`, `results/figures/F01_*` |
| Table 6, Figures 7–9 | `results/tables/T4_case2_per_year.md`, `T5_case2_seeds.md`, `results/figures/F04_*`, `F05_*`, `F06_*` |
| Table 7 | `results/tables/T6_energy_cost_breakdown.md` |
| Table 8 | `results/sensitivity/S6_demand_sensitivity.md` |
| Figure 3 | `results/figures/F00_value_concept.pdf` |
| Figure 5 | `results/figures/F03_case1_training.pdf` |
| Figures 10–12 | `results/figures/F08_*`, `F10_*`, `F12_*` |
| Figure 13 | `results/figures/F07_daily_paired.pdf`, `results/tables/T7_daily_paired.md` |
| Figure 14 | `results/figures/F09_hourly_profiles.pdf` |

## Data

Weather data: PVGIS, European Commission Joint Research Centre,
https://re.jrc.ec.europa.eu/pvg_tools/en/ (© European Union, 2001–2026). Reuse is authorised
provided the source is acknowledged.

## Licence

Code and result files: MIT (see `LICENSE`). The PVGIS file in `data/weather/` is not covered by
that licence and remains under the PVGIS terms above.
