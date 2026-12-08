"""End-to-end pipeline orchestration."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from pathlib import Path
from typing import Sequence

import pandas as pd

from f1_pit_prediction.data.collect import build_dataset
from f1_pit_prediction.data.demo import generate_demo_dataset
from f1_pit_prediction.data.features import engineer_features, target_name
from f1_pit_prediction.models.evaluate import save_report
from f1_pit_prediction.models.train import run_experiment
from f1_pit_prediction.utils.config import load_config, resolve_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="F1 next-lap pit prediction: collect data, train, and compare models."
    )
    parser.add_argument(
        "--config",
        default="config.yaml",
        help="Path to YAML config (default: config.yaml)",
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--demo",
        action="store_true",
        help="Use synthetic demo data instead of FastF1 downloads",
    )
    source.add_argument(
        "--skip-collect",
        action="store_true",
        help="Reuse existing processed parquet if present",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Collect real data from the existing FastF1 cache without network requests",
    )
    parser.add_argument(
        "--benchmark-manifest",
        help="Evaluate on the original lap cohort recorded in this JSON manifest",
    )
    parser.add_argument(
        "--events",
        nargs="*",
        default=None,
        help="Optional FastF1 event names to limit collection",
    )
    parser.add_argument(
        "--horizon",
        type=int,
        help="Predict a pit entry within this many laps (default: config horizon, 1)",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Debug logging",
    )
    return parser


def _benchmark_laps(features: pd.DataFrame, cohort: dict) -> pd.DataFrame:
    keys = ["RaceId", "Driver", "LapNumber"]
    excluded = pd.MultiIndex.from_tuples(cohort["excluded_corrected_laps"], names=keys)
    lap_keys = pd.MultiIndex.from_frame(features[keys])
    matched = features.loc[~lap_keys.isin(excluded)]
    rows = matched[[*keys, "PitNextLap"]].sort_values(keys)
    digest = hashlib.sha256(rows.to_csv(index=False, lineterminator="\n").encode("utf-8"))
    if digest.hexdigest() != cohort["sorted_lap_keys_and_target_csv_sha256"]:
        raise ValueError("Lap keys or labels differ from the frozen benchmark cohort.")
    return matched


def run(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.demo and args.benchmark_manifest:
        parser.error("--benchmark-manifest requires real race data")
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    log = logging.getLogger("pipeline")
    config = load_config(args.config)
    if args.horizon:
        config["horizon"] = args.horizon
    horizon = int(config.get("horizon", 1))
    if horizon < 1:
        parser.error("--horizon must be at least 1")
    if horizon > 1:
        if args.benchmark_manifest:
            parser.error("--benchmark-manifest is for the next-lap target")
        # Keep each horizon's table and outputs apart.
        processed = Path(config["data"]["processed_path"])
        config["data"]["processed_path"] = str(processed.with_stem(f"{processed.stem}_h{horizon}"))
        for key, path in config["outputs"].items():
            config["outputs"][key] = f"{path}_h{horizon}"

    processed_path = resolve_path(config["data"]["processed_path"])
    processed_path.parent.mkdir(parents=True, exist_ok=True)

    if args.skip_collect and processed_path.exists():
        log.info("Loading processed features from %s", processed_path)
        features = pd.read_parquet(processed_path)
        if target_name(horizon) not in features.columns:
            raise ValueError("Processed table has a different target. Rerun without --skip-collect.")
        if "RaceProgress" in features.columns:
            raise ValueError("Legacy features detected. Rerun without --skip-collect.")
    else:
        if args.demo:
            log.info("Generating synthetic demo dataset ...")
            raw = generate_demo_dataset(
                n_rows=int(config["data"].get("demo_rows", 8000)),
                seed=int(config["split"]["random_state"]),
            )
        else:
            log.info("Collecting race data via FastF1 ...")
            raw = build_dataset(config, events=args.events, offline=args.offline)

        log.info("Engineering features (%d raw laps) ...", len(raw))
        features = engineer_features(raw, horizon)
        features.to_parquet(processed_path, index=False)
        log.info("Saved processed features → %s (%d rows)", processed_path, len(features))

    benchmark = None
    if args.benchmark_manifest:
        benchmark = json.loads(resolve_path(args.benchmark_manifest).read_text(encoding="utf-8"))
        features = _benchmark_laps(features, benchmark["cohort"])
        log.info("Frozen benchmark cohort: %d labeled laps", len(features))

    log.info("Running model comparison with group-aware CV ...")
    experiment = run_experiment(features, config)
    if benchmark and experiment["split_info"]["test_race_ids"] != benchmark["split"]["test_race_ids"]:
        raise ValueError("Held-out races differ from the frozen benchmark.")
    report_path = save_report(experiment, config)

    print("\n=== Cross-validation (GroupKFold) ===")
    print(experiment["cv_results"].to_string(index=False))
    print("\n=== Held-out test (whole races) ===")
    print(experiment["test_results"].to_string(index=False))
    print(f"\nReport written to {report_path}")
    print(f"Best model saved under {resolve_path(config['outputs']['models_dir'])}")
    return 0
