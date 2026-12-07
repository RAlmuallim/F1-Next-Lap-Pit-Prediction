"""Synthetic demo dataset when FastF1 data is unavailable."""

from __future__ import annotations

import numpy as np
import pandas as pd


TRACKS = [
    "Bahrain Grand Prix",
    "Saudi Arabian Grand Prix",
    "Australian Grand Prix",
    "Japanese Grand Prix",
    "Chinese Grand Prix",
    "Miami Grand Prix",
    "Emilia Romagna Grand Prix",
    "Monaco Grand Prix",
    "Canadian Grand Prix",
    "Spanish Grand Prix",
    "Austrian Grand Prix",
    "British Grand Prix",
    "Hungarian Grand Prix",
    "Belgian Grand Prix",
    "Dutch Grand Prix",
    "Italian Grand Prix",
    "Azerbaijan Grand Prix",
    "Singapore Grand Prix",
    "United States Grand Prix",
    "Mexico City Grand Prix",
    "São Paulo Grand Prix",
    "Las Vegas Grand Prix",
    "Qatar Grand Prix",
    "Abu Dhabi Grand Prix",
]

COMPOUNDS = ["SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET"]
DRIVERS = [f"D{i:02d}" for i in range(1, 21)]


def generate_demo_dataset(n_rows: int = 8000, seed: int = 42) -> pd.DataFrame:
    """
    Generate synthetic lap rows with a realistic pit-next-lap signal.

    Pit probability rises with tyre life, soft compounds, late race progress,
    and rain — enough structure for models to learn and be compared.
    """
    rng = np.random.default_rng(seed)
    rows: list[dict] = []

    races_needed = max(8, n_rows // 400)
    for race_idx in range(races_needed):
        year = 2023 + (race_idx % 2)
        track = TRACKS[race_idx % len(TRACKS)]
        race_id = f"{year}_{track.replace(' ', '_')}"
        race_laps = int(rng.integers(50, 72))
        raining = bool(rng.random() < 0.12)
        track_temp = float(rng.normal(42 if not raining else 28, 4))
        air_temp = track_temp - float(rng.uniform(5, 12))
        humidity = float(rng.uniform(40, 90 if raining else 70))

        for driver_i, driver in enumerate(DRIVERS):
            stint = 1
            tyre_life = 1
            compound = rng.choice(COMPOUNDS[:3] if not raining else COMPOUNDS[3:], p=None)
            if raining:
                compound = rng.choice(["INTERMEDIATE", "WET"], p=[0.7, 0.3])
            else:
                compound = rng.choice(["SOFT", "MEDIUM", "HARD"], p=[0.35, 0.4, 0.25])

            fresh = True
            base_pace = 90 + rng.normal(0, 1.2) + driver_i * 0.05
            position = driver_i + 1

            for lap in range(1, race_laps + 1):
                progress = lap / race_laps
                # Hazard for pitting on *next* lap
                hazard = 0.01
                hazard += 0.004 * max(0, tyre_life - 8)
                hazard += 0.02 if compound == "SOFT" else 0.0
                hazard += 0.01 if compound == "MEDIUM" else 0.0
                hazard += 0.03 if raining and compound in {"SOFT", "MEDIUM", "HARD"} else 0.0
                hazard += 0.015 if progress > 0.55 and stint == 1 else 0.0
                hazard += 0.01 if progress > 0.75 else 0.0
                hazard = min(hazard, 0.45)

                pit_next = int(rng.random() < hazard)
                # Realize pit on this lap if previous row said so (handled via generation order)
                pit_this = 0
                is_pit_out = 0

                lap_time = (
                    base_pace
                    + 0.08 * max(0, tyre_life - 5)
                    + (0.4 if compound == "HARD" else 0.0)
                    + rng.normal(0, 0.25)
                )

                rows.append(
                    {
                        "Year": year,
                        "Track": track,
                        "RaceId": race_id,
                        "Driver": driver,
                        "Team": f"Team{driver_i % 10}",
                        "LapNumber": lap,
                        "Stint": stint,
                        "Position": position,
                        "Compound": compound,
                        "TyreLife": tyre_life,
                        "FreshTyre": fresh,
                        "LapTimeSeconds": lap_time,
                        "PitInThisLap": pit_this,
                        "IsPitOutLap": is_pit_out,
                        "TrackTemp": track_temp + rng.normal(0, 0.3),
                        "AirTemp": air_temp + rng.normal(0, 0.3),
                        "Humidity": humidity,
                        "Rainfall": raining,
                        "TrackStatus": "1",
                        "_pit_next_planned": pit_next,
                    }
                )

                # Advance tyre / stint state
                if pit_next and lap < race_laps:
                    # Next lap will be marked as pit-in when we materialize labels from shift;
                    # here we reset after "pit" for subsequent generation realism.
                    stint += 1
                    tyre_life = 1
                    fresh = True
                    if raining:
                        compound = rng.choice(["INTERMEDIATE", "WET"], p=[0.75, 0.25])
                    else:
                        compound = rng.choice(["SOFT", "MEDIUM", "HARD"], p=[0.25, 0.45, 0.3])
                else:
                    tyre_life += 1
                    fresh = False

                # Small position jitter
                position = int(np.clip(position + rng.integers(-1, 2), 1, 20))

    df = pd.DataFrame(rows)

    # Materialize PitInThisLap from previous lap's planned pit-next
    df = df.sort_values(["RaceId", "Driver", "LapNumber"]).reset_index(drop=True)
    df["PitInThisLap"] = (
        df.groupby(["RaceId", "Driver"])["_pit_next_planned"].shift(1).fillna(0).astype(int)
    )
    df["IsPitOutLap"] = (
        df.groupby(["RaceId", "Driver"])["PitInThisLap"].shift(1).fillna(0).astype(int)
    )
    df = df.drop(columns=["_pit_next_planned"])
    df["LapEndSeconds"] = df.groupby(["RaceId", "Driver"])["LapTimeSeconds"].cumsum()

    # Trim whole races until near the requested size (keeps lap sequences intact)
    if len(df) > n_rows:
        kept: list[str] = []
        count = 0
        for race_id, size in df.groupby("RaceId").size().items():
            if count and count + size > n_rows:
                break
            kept.append(str(race_id))
            count += int(size)
        df = df[df["RaceId"].isin(kept)]
    return df.reset_index(drop=True)
