# Variant run: Battery one-way efficiency 0.95 and tank reduced for the real-gas factor 1.2 (MPC and MPC-CPO).
# To use it, copy this file over code/config.py.
# Settings shared by every stage. Results go to runs/<RUN_NAME>/; use a new RUN_NAME
# whenever the plant, the tariff or the demand changes (the variant runs of the paper are
# listed in the README).
RUN_NAME = "store_real"

# Day-ahead planner: import only up to the forecast net load, export only the forecast surplus,
# and charge storage only from that surplus (Eq. 4 of the paper).
PLANNER_NET_BOUNDS = True
PLANNER_GROSS_CHARGE = True
S_RES = 0.3                  # hydrogen reserve level of the terminal value and the real-time layer

# Grid connection and time-of-use tariff (currency/MWh)
GRID_CONNECTED = True
PRICE_IMPORT_24 = [50, 50, 50, 50, 50, 50, 50,                 # 00-06
                   90, 90, 90, 90, 90, 90, 90, 90, 90, 90,     # 07-16
                   150, 150, 150, 150, 150, 150,               # 17-22
                   50]                                         # 23
PRICE_EXPORT = 30.0
PRICE_REF = 90.0             # planner weights are in MWh at this price

# Plant
PV_MWP = 1.8
WIND_MW = 4.0
LOAD_SCALE = 1.0             # IEEE 33-bus nominal load (3.715 MW)
BESS_P_MW = 1.2
BESS_USABLE_MWH = 6.0        # SoC 0.2-0.9
BESS_ETA = 0.95   # one-way efficiency
FC_MW = 1.0
EL_MW = 1.0
TANK_M3 = 500.0 / 1.2        # 5-350 bar, real-gas factor 1.2
S_CONV_MVA = 1.0             # hydrogen converter, >= max(FC_MW, EL_MW)

LAYOUT = {"PV": 33, "WIND": 24, "BESS": 22, "HFC": 6}
CAPACITORS_MVAR = {18: 0.4, 33: 0.3}

# Controller
GUARD_BAND_PU = 0.012
HORIZON = 24
MPC_MODE = "day_ahead"
RT_NO_SHED_CHARGING = True   # storage never charges while importing

MPC_YEARS = [2019, 2020, 2021, 2022, 2023]
WORKERS = 4

# Case 1: CDRL policies that learn the schedule
DRL_ENABLE = True
DRL_MODE = "day_ahead"
DRL_ALGOS = ["fpppo", "pdppo", "focops", "cpo"]
DRL_TEST_YEARS = [2019, 2020, 2021, 2022, 2023]
DRL_SEEDS = list(range(10))
DRL_EPISODES = 300           # one training year per episode
DRL_EVAL_EVERY = 5           # validate on 2017-2018 every N episodes
DRL_DEMO_YEARS = [2013, 2014, 2015, 2016]
DRL_MPC_HINT = True
DRL_IMITATION = True
DRL_REPORT_IMITATION = True
DRL_SELECT_EP0 = False
DRL_BC_EPOCHS = 300
DRL_BC_LOG_STD = -2.3
DRL_FT_LR = 2e-5
DRL_CPO_DELTA = 0.002
DRL_CRITIC_WARMUP = 5
DRL_RESIDUAL = False
DRL_COST_LIMIT = 0.004       # allowed share of hours outside 0.95-1.05 pu
DRL_PPO_ENT = None           # entropy bonus of FP-PPO / PD-PPO; None keeps the library default

# Case 2: MPC-CPO
TARGETS_DRL_ALGO = "cpo"
TARGETS_DRL_EPISODES = 60
TARGETS_DRL_SEEDS = list(range(10))
TARGETS_DRL_LOG_STD = -1.0
TARGETS_DRL_GAMMA = 0.99
TARGETS_ANCHOR_W = [1.0, 1.0]   # w = anchor * 3 ** a; [1, 1] is plain MPC-CPO

PLOT_YEAR = 2020
FIG_FORMATS = ["png", "pdf"]
