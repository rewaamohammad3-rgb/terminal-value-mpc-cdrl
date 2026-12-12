# terminal-value-mpc-cdrl

Code and results for the paper

> **Learning Terminal Storage Values for Model Predictive Control of a Hydrogen–Battery Microgrid**

A day-ahead MPC schedules a grid-connected PV–wind–battery–hydrogen plant on the IEEE 33-bus
feeder under a time-of-use tariff. In MPC-CPO, a CPO agent sets the MPC's end-of-day values of
stored hydrogen and battery energy once a day. It is compared with the MPC, with tuned fixed and
seasonal terminal values, and with four constrained DRL policies (FP-PPO, PD-PPO, FOCOPS, CPO)
that set the 24 h schedule directly. Training years 2005–2016, validation 2017–2018, test 2019–2023.

## Layout

```
code/
  config.py                  settings of the main run (plant, tariff, training; ten seeds)
  configs/                   settings of the other runs in the paper (see below)
  run.py                     job runner used by S1 and S2
  S0_sizing_screen.py        PV/wind sizing and siting screen against the voltage limits
  S1_mpc.py                  MPC on the test years, scored on the nonlinear DistFlow model
  S2_case1_drl.py            Case 1: MPC clone and the four CDRL policies
  S3_case2_mpc_cpo.py        Case 2: MPC-CPO
  S4_results.py              summary tables
  S5_figures.py              paper figures and tables
  S6_terminal_baselines.py   tuned fixed and seasonal terminal values, 48 h horizon
  S7_demand_sensitivity.py   evening peak and ±20 % demand
  train_forecaster.py        residual LSTM forecaster
  core/                      simulation core (see below)
  lib/                       run stages: day-ahead loop, tariff, demonstrations, DRL training
  mpc_drl_targets/           MPC-CPO environment and training loop
  analysis/                  confidence intervals, perfect-foresight reference, water value, sweeps,
                             longer horizons, stressed case, comparison of update rules
data/weather/                PVGIS hourly weather, Hurghada, Egypt, 2005–2023
data/forecasts/              24 h demand, PV and wind forecasts used by the planner, one file per year
data/forecaster/             trained weights of the residual LSTM forecaster
results/                     output of the runs reported in the paper
```

## Running

Python 3.12, `pip install -r code/requirements.txt`, then from `code/`:

```
python S1_mpc.py
python S2_case1_drl.py --workers 8
python S3_case2_mpc_cpo.py --workers 5
python S5_figures.py
python S6_terminal_baselines.py
python S7_demand_sensitivity.py
```

and from `code/analysis/`:

```
python perfect_foresight.py              # perfect-foresight and perfect-forecast rows of Table 7
python water_value.py                    # water-value row of Table 7
python sweep.py wide                     # fixed multipliers on a wide grid
python sweep.py wh 1                     # w_H sweep with w_B = 1 (Figure 11)
python horizon_runs.py                   # 48 h and 7-day horizons
python stats_case1.py
python stats_case2.py
python horizon_ci.py
python gap_table.py
python gap_bars.py
python wh_sweep_fig.py 1
```

Results are written to `code/runs/<RUN_NAME>/`; the analysis scripts write to
`code/runs/main/analysis/` and `code/runs/main/figures/`. `python run.py --quick` runs a two-week
smoke test of S1 and S2. One Case 1 run (one method, test year and seed, 300 episodes) takes
12–19 min, one MPC-CPO seed (60 episodes) about 17 min.

The other runs of the paper use the files in `code/configs/`. Copy one over `code/config.py`, run
the stages it needs, and run the matching analysis script:

| Config | Run | Stages | Analysis |
|---|---|---|---|
| `clone12.py` | MPC clone and Case 1 trained on the MPC schedules of 2005–2016 | S1, S2 | `stats_case1.py` |
| `ppo_ent0.py` | FP-PPO without the entropy bonus | S1, S2 | `stats_case1.py`, `S5_figures.py` |
| `mpccpo_100ep.py` | MPC-CPO trained for 100 episodes | S1, S3 | `S5_figures.py` |
| `mpc_fpppo.py`, `mpc_focops.py` | MPC-CPO loop with FP-PPO or FOCOPS | S1, S3 | `compare_algos.py` |
| `stress1.4.py`, `stress1.4_fpppo.py`, `stress1.4_d01.py` | demand ×1.4, voltage limit 0.02 (0.01) | S1, S2, S3 | `stress_compare.py`, `stress_diag.py` |
| `battery_only.py` | no electrolyser or fuel cell | S1 | `stats_case2.py` |
| `eta095.py`, `tank_realgas.py` | battery efficiency 0.95; tank reduced for the real-gas factor | S1 | — |

`python train_forecaster.py` rebuilds `data/forecasts/` from the weights in `data/forecaster/`
(`--force` retrains them first). The weather cache in `data/weather/cache/` is built on first use.

### Simulation core

| File | Contents |
|---|---|
| `plant_model.py` | PV, wind, battery, supercapacitor and hydrogen models, the 33-bus feeder, the hourly plant environment |
| `weather.py` | hourly PV, wind and demand for one year from the PVGIS file |
| `plant_ratings.py` | PV and wind ratings of the studied plant |
| `settings.py` | guard band and model options applied before a run |
| `planner.py` | day-ahead SOCP (LinDistFlow, converter cone, terminal values), solved with Clarabel |
| `planner_bounds.py`, `battery_losses.py`, `voltage_rows.py`, `curtailment.py` | planner bounds, battery losses, voltage rows for load shedding, curtailment accounting |
| `dispatch.py` | real-time layer that turns the plan into applied set points |
| `controller.py`, `voltage_band.py` | terminal targets, battery ratings and the year runner |
| `indicators.py` | cost, energy and reliability indicators |
| `distflow.py` | nonlinear DistFlow scoring of every executed hour |
| `forecast.py`, `lstm_forecaster.py` | persistence and residual LSTM forecasts |
| `drl_env.py`, `agents.py`, `drl_train.py` | DRL environment, PPO, PD-PPO, FOCOPS and CPO, training loop |

## Results

`results/` holds the main run (same structure as `code/runs/main/`) and, in `results/variants/`,
the settings, indicators and training histories of the other runs.

| Folder / file | Contents |
|---|---|
| `config_used.py` | settings of the run |
| `mpc/` | MPC indicators per test year |
| `drl/` | test results (`result_*.json`), training histories and trained weights (`*.pt`) |
| `values/` | check that MPC-CPO with a zero action reproduces the MPC |
| `baselines/` | tuned fixed and seasonal terminal values, 48 h horizon (S6) |
| `sensitivity/` | demand sensitivity (S7) |
| `horizon/` | 48 h and 7-day horizons, repeated and perfect forecasts |
| `analysis/` | confidence intervals, gap table, perfect-foresight reference, water value, sweeps, stressed case, update rules |
| `tables/`, `figures/`, `numbers.json` | output of `S5_figures.py`, `gap_bars.py` and `wh_sweep_fig.py` |
| `logs/` | training and run logs |

The hourly traces and network files (`.npz`, a few GB) are not included; they are needed to
redraw the hourly figures and to recompute the daily comparisons and confidence intervals, and
are available on request. The logs were written under the internal run names `v8` (first seeds)
and `v11` (further seeds) of the main run.

| Paper | File |
|---|---|
| Table 2 | `results/tables/T1_plant_tariff.md` |
| Table 3 | `code/config.py` |
| Table 4 | `results/drl/history_*.json`, `results/drl/result_*.json` (`minutes`), `results/analysis/stats_case1.md` |
| Table 5, Figure 6 | `results/tables/T2_main_results.md`, `results/analysis/stats_case1.md`, `results/figures/F01_cost_per_year.pdf` |
| Table 6, Figures 7–9 | `results/tables/T4_case2_per_year.md`, `T5_case2_seeds.md`, `results/analysis/stats_case2.md`, `results/figures/F04_*`, `F06_*`, `F05_*` |
| Table 7, Figure 10 | `results/analysis/gap_table.md`, `horizon7d.json`, `pf_*.json`, `water_value.md`, `results/baselines/S6_terminal_baselines.md`, battery-only row: `results/analysis/stats_case2.md`, `results/variants/battery_only/mpc/`; `results/figures/gap_bars.pdf` |
| Figure 11 | `results/analysis/sweep/sweep_wB_1.000.md`, `results/figures/wh_sweep.pdf` |
| Table 8 | `results/analysis/algos.md` |
| Table 9 | `results/analysis/stress.md`, `stress_diag.md` |
| Table 10 | `results/tables/T6_energy_cost_breakdown.md` |
| Table 11 | `results/sensitivity/S7_demand_sensitivity.md` |
| Figure 3 | `results/figures/F00_value_concept.pdf` |
| Figure 5 | `results/figures/F03_case1_training.pdf` |
| Figures 12–14 | `results/figures/F08_operation_day.pdf`, `F10_voltage.pdf`, `F12_power_flows.pdf` |
| Figure 15 | `results/figures/F07_daily_paired.pdf`, `results/tables/T7_daily_paired.md` |
| Figure 16 | `results/figures/F09_hourly_profiles.pdf` |
| Plant-parameter runs (Section 4.7) | `results/variants/eta095/mpc/`, `results/variants/tank_realgas/mpc/` |

## Data

Weather data: PVGIS, European Commission Joint Research Centre,
https://re.jrc.ec.europa.eu/pvg_tools/en/ (© European Union, 2001–2026). Reuse is authorised
provided the source is acknowledged.

## Licence

Code, forecasts and result files: MIT (see `LICENSE`). The PVGIS file in `data/weather/` is not
covered by that licence and remains under the PVGIS terms above.
