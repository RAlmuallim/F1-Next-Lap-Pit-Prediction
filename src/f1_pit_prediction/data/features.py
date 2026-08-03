"""Feature engineering for next-lap pit prediction."""

from __future__ import annotations

import pandas as pd


COMPOUND_FLAGS = {
    "SOFT": "SoftFlag",
    "MEDIUM": "MediumFlag",
    "HARD": "HardFlag",
    "INTERMEDIATE": "InterFlag",
    "WET": "WetFlag",
}


def engineer_features(raw: pd.DataFrame) -> pd.DataFrame:
    """
    Build supervised learning rows from raw lap data.

    Target ``PitNextLap`` is 1 when the same driver pits on the *following* lap
    (PitInTime present on lap n+1). Current pit-in laps are excluded as inputs
    because the decision has already been executed.
    """
    df = raw.copy()
    df = df.sort_values(["RaceId", "Driver", "LapNumber"]).reset_index(drop=True)

    # Target: pit decision realized on the next lap
    df["PitNextLap"] = (
        df.groupby(["RaceId", "Driver"])["PitInThisLap"].shift(-1).fillna(0).astype(int)
    )

    # Race progress (0–1). Prefer max lap in race; fall back per driver.
    race_max = df.groupby("RaceId")["LapNumber"].transform("max")
    df["RaceProgress"] = (df["LapNumber"] / race_max).clip(0, 1)

    # Pace relative to driver's rolling median on current stint (degradation proxy)
    df["LapTimeSeconds"] = pd.to_numeric(df["LapTimeSeconds"], errors="coerce")
    stint_median = df.groupby(["RaceId", "Driver", "Stint"])["LapTimeSeconds"].transform(
        "median"
    )
    df["PaceDelta"] = df["LapTimeSeconds"] - stint_median

    # Gap to leader approximated from position (true interval needs timing; position is robust)
    df["Position"] = pd.to_numeric(df["Position"], errors="coerce")
    df["GapToLeader"] = (df["Position"] - 1).clip(lower=0)

    # Compound one-hot style flags (also keep Compound for categorical encoding)
    compound = df["Compound"].astype(str).str.upper().fillna("UNKNOWN")
    df["Compound"] = compound
    for name, col in COMPOUND_FLAGS.items():
        df[col] = (compound == name).astype(int)

    df["FreshTyre"] = df["FreshTyre"].fillna(False).astype(bool)
    df["Rainfall"] = df["Rainfall"].fillna(False).astype(bool)

    for col in ["TrackTemp", "AirTemp", "Humidity", "TyreLife", "Stint"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Drop laps where we cannot observe the next lap (final lap) or incomplete features
    df = df[df.groupby(["RaceId", "Driver"])["LapNumber"].transform("max") > df["LapNumber"]]

    # Exclude current pit-in / pit-out laps from training rows (decision already made / out-lap noise)
    df = df[(df["PitInThisLap"] == 0) & (df["IsPitOutLap"] == 0)]

    # Drop rows missing critical fields
    required = ["Compound", "TyreLife", "LapNumber", "Position", "Track", "PitNextLap"]
    df = df.dropna(subset=[c for c in required if c in df.columns])

    return df.reset_index(drop=True)
