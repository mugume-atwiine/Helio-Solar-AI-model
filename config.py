"""Paths and run settings. Everything resolves next to this file."""
from pathlib import Path

HERE = Path(__file__).resolve().parent

# --- input data: put these two CSVs in the same folder as this file ---
WEATHER = HERE / "nasa_power_hourly.csv"
LOAD    = HERE / "Atwine_PVsyst_essential.csv"

# --- generated files ---
TRAIN   = HERE / "train.csv"
TRUTH   = HERE / "truth.pkl"
ANN_PKL = HERE / "ann.pkl"
ANF_PKL = HERE / "anfis.pkl"
SURFACE = HERE / "sizing_surface.csv"
FIGURE  = HERE / "sizing_curve.png"

TILT, AZIM = 10, 180          # keep the report's orientation
NIGHT_FIX_W = 48.0            # 5 security + 4 signage @12W vs the 60 W in the load file

def check():
    missing = [p.name for p in (WEATHER, LOAD) if not p.exists()]
    if missing:
        raise FileNotFoundError(
            f"Put these next to config.py: {', '.join(missing)}\n  folder: {HERE}")
    return True
