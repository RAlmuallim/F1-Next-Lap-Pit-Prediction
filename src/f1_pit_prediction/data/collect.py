"""FastF1 race lap collection for pit prediction."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd
from tqdm import tqdm

from f1_pit_prediction.utils.config import resolve_path

logger = logging.getLogger(__name__)


def _timedelta_to_seconds(series: pd.Series) -> pd.Series:
    return series.apply(
        lambda x: x.total_seconds() if pd.notna(x) and hasattr(x, "total_seconds") else pd.NA
    )


def _weather_at_laps(laps: pd.DataFrame, weather: pd.DataFrame) -> pd.DataFrame:
    """Attach nearest weather reading to each lap by session time."""
    if weather is None or weather.empty:
        out = laps.copy()
        out["TrackTemp"] = pd.NA
        out["AirTemp"] = pd.NA
        out["Humidity"] = pd.NA
        out["Rainfall"] = False
        return out

    weather = weather.copy()
    weather["WeatherTimeSeconds"] = _timedelta_to_seconds(weather["Time"]).astype(float)
    laps = laps.copy()
    laps["LapEndSeconds"] = _timedelta_to_seconds(laps["Time"]).astype(float)

    weather_sorted = weather.sort_values("WeatherTimeSeconds")
    laps_sorted = laps.sort_values("LapEndSeconds")

    merged = pd.merge_asof(
        laps_sorted,
        weather_sorted[
            ["WeatherTimeSeconds", "TrackTemp", "AirTemp", "Humidity", "Rainfall"]
        ],
        left_on="LapEndSeconds",
        right_on="WeatherTimeSeconds",
        direction="nearest",
    )
    return merged.drop(columns=["WeatherTimeSeconds", "LapEndSeconds"], errors="ignore")


def collect_race_laps(
    year: int,
    event: str | int,
    cache_dir: str | Path,
) -> pd.DataFrame:
    """Load one race session and return a flat lap-level DataFrame."""
    import fastf1

    cache_path = resolve_path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    fastf1.Cache.enable_cache(str(cache_path))

    session = fastf1.get_session(year, event, "R")
    session.load(laps=True, weather=True, telemetry=False, messages=False)

    laps = session.laps.copy()
    if laps.empty:
        return pd.DataFrame()

    track_name = getattr(session.event, "EventName", str(event))
    race_id = f"{year}_{track_name}".replace(" ", "_")

    weather = session.weather_data
    laps = _weather_at_laps(laps, weather)

    laps["Year"] = year
    laps["Track"] = track_name
    laps["RaceId"] = race_id
    laps["LapTimeSeconds"] = _timedelta_to_seconds(laps["LapTime"])
    laps["PitInThisLap"] = laps["PitInTime"].notna().astype(int)
    laps["IsPitOutLap"] = laps["PitOutTime"].notna().astype(int)

    keep = [
        "Year",
        "Track",
        "RaceId",
        "Driver",
        "Team",
        "LapNumber",
        "Stint",
        "Position",
        "Compound",
        "TyreLife",
        "FreshTyre",
        "LapTimeSeconds",
        "PitInThisLap",
        "IsPitOutLap",
        "TrackTemp",
        "AirTemp",
        "Humidity",
        "Rainfall",
        "TrackStatus",
    ]
    available = [c for c in keep if c in laps.columns]
    return laps[available].reset_index(drop=True)


def list_race_events(year: int, cache_dir: str | Path) -> list[Any]:
    """Return FastF1 event identifiers for race weekends in a season."""
    import fastf1

    cache_path = resolve_path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    fastf1.Cache.enable_cache(str(cache_path))

    schedule = fastf1.get_event_schedule(year, include_testing=False)
    # Conventional races only (exclude sprint-only quirks by requiring a Race)
    events: list[Any] = []
    for _, row in schedule.iterrows():
        # RoundNumber can be used; EventName is more readable for get_session
        if pd.isna(row.get("EventName")):
            continue
        events.append(row["EventName"])
    return events


def build_dataset(config: dict[str, Any], events: list[str] | None = None) -> pd.DataFrame:
    """Download and concatenate race laps for configured seasons."""
    data_cfg = config["data"]
    seasons = data_cfg["seasons"]
    configured_events = events if events is not None else (data_cfg.get("events") or [])
    cache_dir = data_cfg["cache_dir"]
    raw_dir = resolve_path(data_cfg["raw_dir"])
    raw_dir.mkdir(parents=True, exist_ok=True)

    frames: list[pd.DataFrame] = []
    failures: list[str] = []

    for year in seasons:
        year_events = configured_events or list_race_events(year, cache_dir)
        for event in tqdm(year_events, desc=f"Collecting {year}"):
            label = f"{year} {event}"
            try:
                df = collect_race_laps(year, event, cache_dir)
                if df.empty:
                    logger.warning("No laps for %s", label)
                    continue
                frames.append(df)
                out = raw_dir / f"{year}_{str(event).replace(' ', '_')}.parquet"
                df.to_parquet(out, index=False)
            except Exception as exc:  # noqa: BLE001 - continue collecting other races
                logger.warning("Failed %s: %s", label, exc)
                failures.append(f"{label}: {exc}")

    if not frames:
        raise RuntimeError(
            "No race data collected. Check network / FastF1 availability, "
            f"or use --demo. Failures: {failures[:5]}"
        )

    combined = pd.concat(frames, ignore_index=True)
    logger.info("Collected %d laps from %d sessions (%d failures)", len(combined), len(frames), len(failures))
    return combined
