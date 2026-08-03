"""Thin wrapper so `python scripts/run_pipeline.py` works without install."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from f1_pit_prediction.pipeline import run

if __name__ == "__main__":
    raise SystemExit(run())
