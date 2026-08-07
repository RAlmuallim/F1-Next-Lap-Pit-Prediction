# F1 Next-Lap Pit Prediction using Machine Learning Models

**Supervised machine learning pipeline that predicts whether a Formula 1 car will pit on the following lap**, using official timing and weather data from [FastF1](https://docs.fastf1.dev/).

Built as an end-to-end ML project: data ingestion → feature engineering → leakage-aware validation → multi-model comparison → reproducible reports and artifacts.

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-F7931E.svg)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-supported-brightgreen.svg)](https://xgboost.readthedocs.io/)
[![FastF1](https://img.shields.io/badge/Data-FastF1-E10600.svg)](https://docs.fastf1.dev/)

## Model candidates in this project

The workflow is designed to compare multiple modeling families instead of assuming one winner:

- `logistic_regression` (interpretable linear baseline)
- `random_forest` (non-linear bagging baseline)
- `hist_gradient_boosting` (strong tree-boosting baseline)
- `xgboost` (high-capacity boosting model)
- optional `svm` for smaller experiments

Selection is based on **group-aware CV** and **held-out race performance** (especially ROC-AUC / average precision), not just raw accuracy.

---

## Why this problem

Pit timing is one of the highest-leverage decisions in Formula 1. The task is framed as a **binary classification** problem at lap granularity:

> Given everything observable at the end of lap *n*, will this car pit on lap *n+1*?

That framing mirrors a real-time strategy alert: the model must decide **before** the pit entry, not after.

In practice, prediction errors have different race-strategy costs:

- **False negative (missed pit call):** you stay out too long, lose pace on worn tyres, risk undercut exposure, and can miss Safety Car/VSC pit windows.
- **False positive (unnecessary pit call):** you pit too early, add avoidable pit-lane time loss, and may compromise stint length or tyre allocation.

Because these costs are asymmetric by race context, this project emphasizes probability ranking and threshold tuning so strategy teams can adjust precision/recall tradeoffs per scenario.

**Challenges addressed in this repo:**

| Challenge | Approach |
| --- | --- |
| Severe class imbalance (~3–4% positive) | Class weights / `scale_pos_weight`; prioritize ROC-AUC & PR-AUC over accuracy |
| Temporal / race leakage | Labels use *next* lap only; current pit-in/out laps dropped |
| Train–test leakage across related laps | Hold out **entire races**; `GroupKFold` by `RaceId` |
| Heterogeneous inputs | Typed sklearn `Pipeline` with imputation, scaling, and one-hot encoding |

---

## Results (2023–2024 race data)

Evaluated on **~46k engineered laps** across two seasons, with **9 races held out** for testing (~9.2k laps, ~3.7% pit-next rate).

### Held-out test set (unseen races)

| Model | ROC-AUC | Avg. Precision | Recall | Precision | F1 |
| --- | --- | --- | --- | --- | --- |
| **HistGradientBoosting** | **0.832** | **0.152** | **0.787** | 0.114 | 0.200 |
| Random Forest | 0.828 | 0.149 | 0.577 | 0.133 | 0.217 |
| XGBoost | 0.826 | 0.137 | 0.713 | 0.112 | 0.193 |
| Logistic Regression | 0.692 | 0.079 | 0.743 | 0.057 | 0.106 |

### Cross-validation (GroupKFold on training races)

Tree ensembles cluster around **~0.76 CV ROC-AUC**; logistic regression trails at ~0.70 — confirming non-linear feature interactions matter for this task.

**Interpretation:** At the default 0.5 threshold the best model is **high-recall** (catches ~79% of true pit laps) with low precision, which is expected under heavy imbalance and class weighting. Ranking quality (ROC-AUC **0.83** on unseen races) is the primary success metric; threshold tuning can trade precision vs recall for a specific product use case.

Running the pipeline regenerates leaderboards, ROC curves, confusion matrices, and a markdown report under `outputs/`.

### Model visualizations

Cross-validation ROC-AUC comparison:

![Cross-validation ROC-AUC comparison](outputs/figures/cv_roc_auc.png)

ROC curves on held-out races:

![ROC curves on held-out races](outputs/figures/roc_curves.png)

Confusion matrix for the best model:

![Confusion matrix for best model](outputs/figures/confusion_matrix_best.png)

---

## Pipeline overview

```text
FastF1 Race Sessions          Feature Store              Model Zoo + Validation
─────────────────────         ─────────────              ──────────────────────
2023–2024 Race laps    →      PitNextLap labels    →     Logistic Regression
+ weather join                Track / tyre / pace         Random Forest
+ disk cache                  Weather / position          HistGradientBoosting
                              Race-progress signals       XGBoost (optional SVM)
                                     │
                                     ▼
                          Group train/test split
                          GroupKFold CV (k=5)
                                     │
                                     ▼
                          outputs/reports + figures
                          outputs/models/*.joblib
```

1. **Collect** — download Race sessions via FastF1 (cached under `data/cache/`)
2. **Engineer** — build supervised rows with `PitNextLap` target and race-aware features
3. **Split** — hold out whole grands prix so the model never sees laps from test events during training
4. **Compare** — fit multiple classifiers inside preprocessing pipelines; score with Group K-Fold CV
5. **Report** — persist CSV leaderboards, plots, classification report, and the best `joblib` pipeline

---

## Feature engineering

| Category | Features | Role |
| --- | --- | --- |
| **Circuit** | `Track` | Circuit-specific strategy norms |
| **Tyres** | `Compound`, `TyreLife`, `FreshTyre`, compound flags | Degradation & compound choice |
| **Race state** | `LapNumber`, `RaceProgress`, `Stint`, `Position`, `GapToLeader` | When teams typically stop |
| **Pace** | `LapTimeSeconds`, `PaceDelta` (vs stint median) | On-track performance / wear proxy |
| **Weather** | `TrackTemp`, `AirTemp`, `Humidity`, `Rainfall` | Wet/dry compound switches |

**Target definition:** `PitNextLap = 1` iff the same driver records a pit entry on lap *n+1*. Final laps (no observable next lap) and current pit-in / pit-out laps are excluded to avoid trivial leakage.

---

## Models & ML practice

| Model | Notes |
| --- | --- |
| Logistic Regression | Linear baseline with `class_weight="balanced"` |
| Random Forest | Non-linear bagging; `balanced_subsample` |
| HistGradientBoosting | Strong default booster on tabular data |
| XGBoost | Gradient boosting with `scale_pos_weight` for imbalance |
| RBF SVM | Optional (`config.yaml`) — slower on full seasons |

**Validation stack**

- Race-grouped holdout test set (`test_size` of unique `RaceId`s)
- `GroupKFold` cross-validation on training races
- Shared `ColumnTransformer` + `Pipeline` (impute → encode/scale → estimate)
- Metrics: ROC-AUC, average precision, F1, precision, recall, accuracy

Configuration lives in [`config.yaml`](config.yaml) (seasons, features, CV folds, enabled models).

---

## Tech stack

- **Python 3.10+**
- **FastF1** — official F1 timing / weather API
- **pandas / NumPy / PyArrow** — tabular processing & parquet I/O
- **scikit-learn** — preprocessing, CV, classical models
- **XGBoost** — gradient boosting
- **matplotlib / seaborn** — evaluation plots
- **PyYAML / joblib** — config & model persistence

---

## Quick start

```bash
git clone https://github.com/YOUR_USERNAME/f1-pit-prediction.git
cd f1-pit-prediction

python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
# source .venv/bin/activate

pip install -e .
```

### Demo mode (no download)

Synthetic data with a realistic pit hazard — useful for verifying the stack:

```bash
python scripts/run_pipeline.py --demo
```

### Real F1 data

Edit seasons in `config.yaml` (default: **2023, 2024**), then:

```bash
python scripts/run_pipeline.py
```

Limit to specific events:

```bash
python scripts/run_pipeline.py --events "Bahrain Grand Prix" "Monaco Grand Prix" "British Grand Prix"
```

Reuse an existing feature table:

```bash
python scripts/run_pipeline.py --skip-collect
```

FastF1 responses are cached in `data/cache/` so subsequent runs do not re-download the same sessions.

---

## Project structure

```text
f1-pit-prediction/
├── config.yaml                 # Seasons, features, CV, model toggles
├── pyproject.toml              # Installable package
├── requirements.txt
├── scripts/
│   └── run_pipeline.py         # CLI entry (also: f1-pit-predict)
├── src/f1_pit_prediction/
│   ├── data/
│   │   ├── collect.py          # FastF1 ingestion + weather join
│   │   ├── features.py         # Labeling & feature engineering
│   │   └── demo.py             # Synthetic fallback dataset
│   ├── models/
│   │   ├── train.py            # Model zoo, GroupKFold, fit
│   │   └── evaluate.py         # Metrics, plots, report I/O
│   ├── pipeline.py             # Orchestration
│   └── cli.py
├── data/                       # cache / raw / processed (gitignored)
└── outputs/                    # reports, figures, models (gitignored)
```

---

## Outputs

| Artifact | Description |
| --- | --- |
| `data/processed/pit_features.parquet` | Engineered training table |
| `outputs/reports/cv_results.csv` | Cross-validation leaderboard |
| `outputs/reports/test_results.csv` | Held-out race metrics |
| `outputs/reports/report.md` | Narrative summary + classification report |
| `outputs/figures/*.png` | CV comparison, ROC curves, confusion matrix |
| `outputs/models/best_model.joblib` | Full sklearn pipeline (preprocess + estimator) |

---

## Design decisions worth calling out

1. **Predict the next lap, not the current one** — avoids using information that only exists after the pit has started.
2. **Group by race, not by row** — random lap-level splits would leak strategy patterns within the same grand prix.
3. **Accuracy is a trap here** — a naive “never pit” classifier is ~96% accurate; ROC-AUC and average precision are reported first.
4. **Pipelines over ad-hoc transforms** — the same preprocessing fitted in CV folds is what gets serialized for inference.
5. **Config-driven experimentation** — seasons, feature lists, and model enable flags change without editing training code.

---

## Possible extensions

- Real interval gaps (vs position-based proxies) and Safety Car / VSC flags as features
- Decision-threshold tuning for precision–recall tradeoffs
- Hyperparameter search (Optuna / RandomizedSearchCV) under `GroupKFold`
- SHAP explanations for strategy interpretability
- Live / replay inference CLI over a loaded session

---

## License

This project is licensed under the [MIT License](LICENSE).
