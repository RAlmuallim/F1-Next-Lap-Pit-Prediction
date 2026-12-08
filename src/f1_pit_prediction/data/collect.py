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


def _asof_at_lap_end(
    laps: pd.DataFrame, observations: pd.DataFrame, *, by: list[str] | None = None
) -> pd.DataFrame:
    """Look up timestamped observations while preserving lap row order."""
    keys = ["Time", *(by or [])]
    lap_times = laps[keys].reset_index(drop=True).rename_axis("LapRow").reset_index()
    # FastF1 caches can mix timedelta units (us vs ns); merge_asof needs one.
    lap_times["Time"] = lap_times["Time"].astype("timedelta64[ns]")
    observations = observations.assign(Time=observations["Time"].astype("timedelta64[ns]"))
    latest = pd.merge_asof(
        lap_times.dropna(subset=keys).sort_values("Time", kind="stable"),
        observations.dropna(subset=keys).sort_values("Time", kind="stable"),
        on="Time",
        by=by,
        direction="backward",
    )
    return latest.set_index("LapRow").reindex(range(len(laps)))


def _weather_at_laps(laps: pd.DataFrame, weather: pd.DataFrame) -> pd.DataFrame:
    """Attach the last weather reading at or before each lap's end."""
    columns = ["TrackTemp", "AirTemp", "Humidity", "Rainfall"]
    out = laps.copy()
    if weather is None or weather.empty:
        for name in columns:
            out[name] = pd.NA
        return out

    latest = _asof_at_lap_end(laps, weather[["Time", *columns]])
    for name in columns:
        out[name] = latest[name].to_numpy()
    return out


def _tyres_at_laps(laps: pd.DataFrame, updates: pd.DataFrame) -> pd.DataFrame:
    """Use pit exits already observed and tyre messages received by lap end."""
    out = laps.sort_values(["DriverNumber", "LapNumber"]).copy()
    pit_exit = out["PitOutTime"].le(out["Time"]) & out["LapNumber"].gt(1)
    out["Stint"] = pit_exit.groupby(out["DriverNumber"], dropna=False).cumsum() + 1
    stint_lap = out.groupby(["DriverNumber", "Stint"]).cumcount() + 1

    fields = ["Compound", "StartLaps", "FreshTyre"]
    messages = updates.rename(columns={"Driver": "DriverNumber", "New": "FreshTyre"})[
        ["Time", "DriverNumber", "Stint", *fields]
    ].dropna(subset=fields, how="all").sort_values("Time", kind="stable")
    messages["Stint"] = messages["Stint"] + 1  # FastF1 message stints start at zero.
    messages[fields] = messages.groupby(["DriverNumber", "Stint"])[fields].ffill()

    latest = _asof_at_lap_end(out, messages, by=["DriverNumber", "Stint"])
    out["Compound"] = latest["Compound"].to_numpy()
    out["FreshTyre"] = latest["FreshTyre"].to_numpy()
    out["TyreLife"] = latest["StartLaps"].to_numpy() + stint_lap
    return out


def collect_race_laps(
    year: int,
    event: str | int,
    cache_dir: str | Path,
    *,
    offline: bool = False,
) -> pd.DataFrame:
    """Load one race session and return a flat lap-level DataFrame."""
    import fastf1
    from fastf1 import _api

    cache_path = resolve_path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    fastf1.Cache.enable_cache(str(cache_path))
    fastf1.Cache.offline_mode(offline)

    session = fastf1.get_session(year, event, "R")
    session.load(laps=True, weather=True, telemetry=False, messages=False)

    laps = session.laps.copy()
    if laps.empty:
        return pd.DataFrame()

    track_name = getattr(session.event, "EventName", str(event))
    race_id = f"{year}_{track_name}".replace(" ", "_")

    weather = session.weather_data
    laps = _weather_at_laps(laps, weather)
    # Session.laps backdates delayed tyre corrections to the start of a stint.
    laps = _tyres_at_laps(laps, _api.timing_app_data(session.api_path))

    laps["Year"] = year
    laps["Track"] = track_name
    laps["RaceId"] = race_id
    laps["LapTimeSeconds"] = _timedelta_to_seconds(laps["LapTime"])
    laps["LapEndSeconds"] = _timedelta_to_seconds(laps["Time"])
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
        "LapEndSeconds",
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


def list_race_events(year: int, cache_dir: str | Path, *, offline: bool = False) -> list[Any]:
    """Return FastF1 event identifiers for race weekends in a season."""
    import fastf1

    cache_path = resolve_path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    fastf1.Cache.enable_cache(str(cache_path))
    fastf1.Cache.offline_mode(offline)

    schedule = fastf1.get_event_schedule(year, include_testing=False)
    # Conventional races only (exclude sprint-only quirks by requiring a Race)
    events: list[Any] = []
    for _, row in schedule.iterrows():
        # RoundNumber can be used; EventName is more readable for get_session
        if pd.isna(row.get("EventName")):
            continue
        events.append(row["EventName"])
    return events


def build_dataset(
    config: dict[str, Any], events: list[str] | None = None, *, offline: bool = False
) -> pd.DataFrame:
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
        year_events = configured_events or list_race_events(year, cache_dir, offline=offline)
        for event in tqdm(year_events, desc=f"Collecting {year}"):
            label = f"{year} {event}"
            try:
                df = collect_race_laps(year, event, cache_dir, offline=offline)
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
