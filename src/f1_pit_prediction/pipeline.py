"""End-to-end pipeline orchestration."""

from __future__ import annotations

import argparse
import logging
from typing import Sequence

from f1_pit_prediction.data.collect import build_dataset
from f1_pit_prediction.data.demo import generate_demo_dataset
from f1_pit_prediction.data.features import engineer_features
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
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Use synthetic demo data instead of FastF1 downloads",
    )
    parser.add_argument(
        "--skip-collect",
        action="store_true",
        help="Reuse existing processed parquet if present",
    )
    parser.add_argument(
        "--events",
        nargs="*",
        default=None,
        help="Optional FastF1 event names to limit collection",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Debug logging",
    )
    return parser


def run(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    log = logging.getLogger("pipeline")
    config = load_config(args.config)

    processed_path = resolve_path(config["data"]["processed_path"])
    processed_path.parent.mkdir(parents=True, exist_ok=True)

    if args.skip_collect and processed_path.exists():
        log.info("Loading processed features from %s", processed_path)
        import pandas as pd

        features = pd.read_parquet(processed_path)
    else:
        if args.demo:
            log.info("Generating synthetic demo dataset ...")
            raw = generate_demo_dataset(
                n_rows=int(config["data"].get("demo_rows", 8000)),
                seed=int(config["split"]["random_state"]),
            )
        else:
            log.info("Collecting race data via FastF1 ...")
            try:
                raw = build_dataset(config, events=args.events)
            except Exception as exc:  # noqa: BLE001
                log.error("FastF1 collection failed: %s", exc)
                log.info("Falling back to synthetic demo data")
                raw = generate_demo_dataset(
                    n_rows=int(config["data"].get("demo_rows", 8000)),
                    seed=int(config["split"]["random_state"]),
                )

        log.info("Engineering features (%d raw laps) ...", len(raw))
        features = engineer_features(raw)
        features.to_parquet(processed_path, index=False)
        log.info("Saved processed features → %s (%d rows)", processed_path, len(features))

    log.info("Running model comparison with group-aware CV ...")
    experiment = run_experiment(features, config)
    report_path = save_report(experiment, config)

    print("\n=== Cross-validation (GroupKFold) ===")
    print(experiment["cv_results"].to_string(index=False))
    print("\n=== Held-out test (whole races) ===")
    print(experiment["test_results"].to_string(index=False))
    print(f"\nReport written to {report_path}")
    print(f"Best model saved under {resolve_path(config['outputs']['models_dir'])}")
    return 0
