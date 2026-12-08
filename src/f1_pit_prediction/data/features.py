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


DRIVER_GROUP = ["RaceId", "Driver"]


def build_lap_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Compute lap-end features without requiring a following lap or a label."""
    df = raw.sort_values([*DRIVER_GROUP, "LapNumber"]).reset_index(drop=True)
    df["LapTimeSeconds"] = pd.to_numeric(df["LapTimeSeconds"], errors="coerce")
    for col in ["TrackTemp", "AirTemp", "Humidity", "TyreLife", "Stint"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    stint_median = df.groupby([*DRIVER_GROUP, "Stint"])["LapTimeSeconds"].transform(
        lambda lap_times: lap_times.expanding().median()
    )
    df["PaceDelta"] = df["LapTimeSeconds"] - stint_median

    # Gap to leader approximated from position (true interval needs timing; position is robust)
    df["Position"] = pd.to_numeric(df["Position"], errors="coerce")
    df["GapToLeader"] = (df["Position"] - 1).clip(lower=0)

    status = df["TrackStatus"].astype("string").fillna("")
    df["SafetyCar"] = status.str.contains("4", regex=False).astype(int)
    df["VSC"] = status.str.contains("[67]").astype(int)

    df = _add_gaps(df)

    # Compound one-hot style flags (also keep Compound for categorical encoding)
    compound = df["Compound"].astype("string").str.upper().fillna("UNKNOWN")
    df["Compound"] = compound
    for name, col in COMPOUND_FLAGS.items():
        df[col] = (compound == name).astype(int)

    df["FreshTyre"] = df["FreshTyre"].astype("boolean")
    df["Rainfall"] = df["Rainfall"].astype("boolean")
    return df


def _add_gaps(df: pd.DataFrame) -> pd.DataFrame:
    """Gaps to neighbouring cars using only line crossings seen by this lap's end."""
    t = pd.to_numeric(df["LapEndSeconds"], errors="coerce").rename("t")
    timed = df.loc[t.notna(), ["RaceId", "LapNumber"]].join(t).sort_values("t")
    same_lap = timed.groupby(["RaceId", "LapNumber"])["t"]
    # Car ahead on this lap crossed the line before us, so its gap is already known.
    df["GapAhead"] = timed["t"] - same_lap.shift(1)
    # Car behind crosses this lap's line later; use its previous-lap crossing if already seen.
    behind = same_lap.shift(-1).reindex(df.index)
    prev_behind = behind.groupby([df["RaceId"], df["Driver"]]).shift(1)
    prev_t = t.groupby([df["RaceId"], df["Driver"]]).shift(1)
    df["GapBehind"] = (prev_behind - prev_t).where(prev_behind <= t)
    return df


def target_name(horizon: int = 1) -> str:
    return "PitNextLap" if horizon == 1 else f"PitWithin{horizon}Laps"


def engineer_features(raw: pd.DataFrame, horizon: int = 1) -> pd.DataFrame:
    """Build supervised rows labelled 1 if the driver pits within the next ``horizon`` recorded laps.

    Rows without ``horizon`` following laps are dropped so a late retirement can't hide a stop.
    """
    df = build_lap_features(raw)
    pits = df.groupby(DRIVER_GROUP)["PitInThisLap"]
    future = pd.concat([pits.shift(-k) for k in range(1, horizon + 1)], axis=1)
    df = df.loc[future.notna().all(axis=1)].copy()
    df[target_name(horizon)] = future.loc[df.index].max(axis=1).astype(int)

    # Exclude current pit-in / pit-out laps from training rows (decision already made / out-lap noise)
    df = df[(df["PitInThisLap"] == 0) & (df["IsPitOutLap"] == 0)]

    # Drop rows missing critical fields
    required = ["Compound", "TyreLife", "LapNumber", "Position", "Track"]
    df = df.dropna(subset=[c for c in required if c in df.columns])

    return df.reset_index(drop=True)
