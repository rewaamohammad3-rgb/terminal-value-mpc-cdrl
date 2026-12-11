"""Folders shared by the analysis scripts."""
import os

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.path.join(CODE, "runs")
MAIN = os.path.join(RUNS, "main")
OUT = os.path.join(MAIN, "analysis")
FIG = os.path.join(MAIN, "figures")


def run(name):
    return os.path.join(RUNS, name)
