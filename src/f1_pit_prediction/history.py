"""Five-lap history features: pace delta, tyre age and a missing flag per lap,
plus a pace trend. Windows stay within one driver, race and stint and use only
laps completed by the end of lap n."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from f1_pit_prediction.data.features import build_lap_features

WINDOW = 5
STEP_FEATURES = ["PaceDelta", "TyreLife"]
STINT = ["RaceId", "Driver", "Stint"]
KEYS = ["RaceId", "Driver", "LapNumber"]


def seq_columns() -> list[str]:
    """Window columns, oldest step first, each step = (*STEP_FEATURES, Missing)."""
    return [f"{f}_lag{k}" for k in range(WINDOW - 1, -1, -1) for f in [*STEP_FEATURES, "Missing"]]


def history_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Return KEYS + window columns + PaceTrend for every lap in ``raw``."""
    laps = build_lap_features(raw)[[*KEYS, "Stint", *STEP_FEATURES]]
    out = laps[KEYS].copy()
    for k in range(WINDOW):
        prev = laps[[*STINT, "LapNumber", *STEP_FEATURES]].copy()
        prev["LapNumber"] += k  # lap n-k lines up with lap n
        lagged = laps[[*STINT, "LapNumber"]].merge(prev, on=[*STINT, "LapNumber"], how="left")
        for f in STEP_FEATURES:
            out[f"{f}_lag{k}"] = lagged[f].to_numpy()
        out[f"Missing_lag{k}"] = lagged["PaceDelta"].isna().astype(int).to_numpy()

    # Least-squares slope of pace delta over the available window laps (s/lap).
    pace = np.column_stack([out[f"PaceDelta_lag{k}"] for k in range(WINDOW - 1, -1, -1)])
    t = np.where(np.isnan(pace), np.nan, np.arange(WINDOW, dtype=float))
    with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # rows with no pace history
        dt = t - np.nanmean(t, axis=1, keepdims=True)
        dp = pace - np.nanmean(pace, axis=1, keepdims=True)
        out["PaceTrend"] = np.nansum(dt * dp, axis=1) / np.nansum(dt * dt, axis=1)
    return out
