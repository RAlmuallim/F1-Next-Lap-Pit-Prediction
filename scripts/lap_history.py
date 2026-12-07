"""Compare HistGB with and without lap-history features against MLP, GRU and TCN.

    python scripts/lap_history.py [--demo] [--models hgb_base hgb mlp gru tcn]
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from f1_pit_prediction.data.demo import generate_demo_dataset  # noqa: E402
from f1_pit_prediction.data.features import engineer_features  # noqa: E402
from f1_pit_prediction.history import KEYS, evaluate, history_features, seq_columns  # noqa: E402
from f1_pit_prediction.models.train import build_preprocessor, group_train_test_split, prepare_xy  # noqa: E402
from f1_pit_prediction.pipeline import _benchmark_laps  # noqa: E402
from f1_pit_prediction.utils.config import load_config, resolve_path  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--demo", action="store_true")
    p.add_argument("--models", nargs="+", default=["hgb_base", "hgb", "mlp", "gru", "tcn"])
    p.add_argument("--seeds", type=int, default=5, help="seeds per model")
    p.add_argument("--budget", type=float, default=20, help="false alerts per race")
    p.add_argument("--benchmark-manifest", default=None if "--demo" in sys.argv else "benchmarks/2023-2024.json")
    args = p.parse_args()

    config = load_config()
    if args.demo:
        raw = generate_demo_dataset(int(config["data"]["demo_rows"]), seed=config["split"]["random_state"])
    else:
        files = sorted(resolve_path(config["data"]["raw_dir"]).glob("*.parquet"))
        raw = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    df = engineer_features(raw)
    if args.benchmark_manifest:
        manifest = json.loads(resolve_path(args.benchmark_manifest).read_text(encoding="utf-8"))
        df = _benchmark_laps(df, manifest["cohort"])
    df = df.merge(history_features(raw), on=KEYS, how="left", validate="one_to_one")

    hist_cfg = copy.deepcopy(config)
    hist_cfg["features"]["numeric"] += ["PaceTrend", *seq_columns()]  # window last, oldest step first
    rows = []
    for name in args.models:
        cfg = config if name == "hgb_base" else hist_cfg
        X, y, g, cat, num = prepare_xy(df, cfg)
        X_tr, X_te, y_tr, y_te, g_tr, g_te = group_train_test_split(
            X, y, g, config["split"]["test_size"], config["split"]["random_state"]
        )
        if args.benchmark_manifest:
            assert sorted(g_te.unique()) == manifest["split"]["test_race_ids"], "holdout races changed"
        kind = "hgb" if name.startswith("hgb") else name
        for seed in range(args.seeds):
            res = evaluate(
                kind, lambda: build_preprocessor(cat, num),
                X_tr, y_tr.to_numpy(), g_tr.to_numpy(), X_te, y_te.to_numpy(), g_te.to_numpy(),
                seed, args.budget, n_splits=config["cv"]["n_splits"],
            )
            rows.append({"model": name, "seed": seed, **res})
            print(rows[-1], flush=True)

    res = pd.DataFrame(rows).drop(columns="seed").groupby("model", sort=False)
    table = res.mean().round(4)
    table["test_ap_std"] = res["test_ap"].std().round(4)
    print(f"\nHoldout: {g_te.nunique()} races, {int(y_te.sum())} positives; budget {args.budget:g} false alerts/race")
    print(table.to_string())


if __name__ == "__main__":
    main()
