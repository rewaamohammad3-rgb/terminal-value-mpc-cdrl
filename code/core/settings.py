"""Settings applied to the planner, the plant and the forecasts before a run."""
import os


import planner as M2

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.normpath(os.path.join(HERE, "..", "..", "data"))
FORECAST = "forecast_residual_%d.npy"

PLANT_RATINGS = True
GEN_SCALE = 1.5
PLANT_SPLIT = (1.0, 1.2379)

GUARD_BAND_PU = 0.012

BATTERY_LOSSES = True
VOLTAGE_ROWS = True
PLANNER_BOUNDS = True
CURTAILMENT = True


def forecast_dir():
    """Folder of the 24 h forecasts used by the planner."""
    return os.path.join(DATA, "forecasts")


def apply(margin=GUARD_BAND_PU, battery=None, shed=None, bound=None, curtail=None):
    """Set the planning guard band and the model options. Returns the band as it was."""
    if PLANT_RATINGS:
        apply_plant()
    was = M2.V_MARGIN
    M2.V_MARGIN = margin
    M2.V_LO = (0.95 + margin) ** 2
    M2.V_HI = (1.05 - margin) ** 2
    if BATTERY_LOSSES if battery is None else battery:
        import battery_losses
        battery_losses.apply(verbose=False)
    if VOLTAGE_ROWS if shed is None else shed:
        import voltage_rows
        voltage_rows.apply(verbose=False)
    if PLANNER_BOUNDS if bound is None else bound:
        import planner_bounds
        planner_bounds.apply(verbose=False)
    if CURTAILMENT if curtail is None else curtail:
        import curtailment
        curtailment.apply(verbose=False)
    return was


def apply_plant(scale=None):
    """Set the PV and wind ratings of the studied plant. Safe to call more than once."""
    import plant_ratings
    if PLANT_SPLIT is not None and scale is None:
        return plant_ratings.apply_split(*PLANT_SPLIT)
    return plant_ratings.apply(GEN_SCALE if scale is None else scale)
