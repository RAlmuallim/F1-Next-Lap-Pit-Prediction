# F1 Next-Lap Pit Prediction Using Machine Learning Models

Given the information available when a Formula 1 driver finishes lap *n*, this project estimates the probability they will enter the pits on lap *n+1*. It uses FastF1 race data and compares logistic regression, random forest, histogram gradient boosting, and XGBoost.

## Why predict a pit stop one lap ahead?

Tyre wear, traffic, changing weather, and Safety Car or Virtual Safety Car periods can make a pit window open or close within a lap. A next-lap forecast gives a strategy analyst an earlier signal to review. The target is the pit entry that actually occurred in the race.

- **Missed pit entry (false negative).** An analyst can miss the chance to prepare for a stop or to review an undercut or Safety Car window. An extra lap on worn tyres can also cost time.
- **False alarm (false positive).** A false alarm can distract the team from the calls that need attention. Acting on a premature call can cost pit-lane time, send the driver back into traffic, or leave a longer stint on the next tyre set.

The costs vary by stint and race state, so the pipeline reports how well the models rank likely pit entries and what happens at a fixed threshold.

## How the validation changed

The original pipeline held out entire grands prix and used `GroupKFold` by race on the training set. That kept laps from the same event out of both sides of a split. It still built features from completed races before splitting them, so an early lap could carry information from later in the same race, even in the holdout.

| Input | Original calculation | Correction |
| --- | --- | --- |
| Pace | `PaceDelta` used the driver's median over the entire stint. | Subtract the expanding median through the current lap, grouped by race, driver, and stint and ordered by lap. The median resets at each stint. |
| Race distance | `RaceProgress` divided the lap number by the completed race's maximum lap. | Remove `RaceProgress` and keep the current `LapNumber`. |
| Weather | The nearest weather observation could come from after the lap ended. | Join the last reading at or before lap end. Missing readings stay missing. |
| Tyres | FastF1 could apply a later tyre correction to the start of a stint. | Count observed pit exits and join the timestamped tyre updates available for that stint by lap end. |
| XGBoost class weight | The negative-to-positive ratio included validation and holdout labels. | Compute the ratio from each fold's training labels, and recompute it from all training races for the final fit. |

## Verified results on 2023–24 races

The corrected and legacy runs used the same **46 races**, **46,685 labeled laps**, nine held-out races, labels, and model hyperparameters. The 37 training races contained 37,446 laps with 1,250 positives (**3.34%**). The held-out races contained 9,239 laps with 338 positives (**3.66%**).

The table shows **matched legacy rerun → corrected**. Precision and recall use the same fixed threshold of 0.5.

| Model | Average precision | ROC-AUC | Precision @ 0.5 | Recall @ 0.5 |
| --- | ---: | ---: | ---: | ---: |
| HistGradientBoosting | 0.1518 → 0.1411 | 0.8324 → 0.8134 | 0.1144 → 0.1058 | 0.7870 → 0.7041 |
| XGBoost | 0.1442 → 0.1365 | 0.8214 → 0.7919 | 0.1142 → 0.1014 | 0.7130 → 0.6479 |
| Random Forest | 0.1485 → 0.1296 | 0.8280 → 0.7959 | 0.1334 → 0.1355 | 0.5769 → 0.4882 |
| Logistic Regression | 0.0792 → 0.0675 | 0.6924 → 0.6952 | 0.0572 → 0.0635 | 0.7426 → 0.6953 |

Average precision fell for all four models after removing the retrospective signals. The corrected scores better reflect the inputs available at lap end. HistGradientBoosting led the holdout on average precision (**0.1411**). XGBoost led five-fold training-race cross-validation on mean average precision (**0.1114**) and was selected for the saved model and confusion matrix.

The saved run behind the historical README put XGBoost at **0.1366 average precision** and **0.8263 ROC-AUC**. The matched legacy rerun used the same environment as the corrected benchmark and produced the values shown above. Both legacy runs used future information. The corrected tyre join also made 34 additional negative training laps from the 2023 Canadian Grand Prix eligible. The matched comparison uses the exact original cohort, and the default pipeline includes the additional laps.

The [benchmark manifest](benchmarks/2023-2024.json) records the exact nine held-out race IDs, the raw snapshot hashes, the cohort and label checks, software versions, and results for each run. FastF1 reconstructs some historical timing and position from later packets. This evaluation used historical lap timestamps. Live feed arrival times and latency remain unverified.

## Pipeline overview

```text
FastF1 race sessions + local cache
  -> lap-end timing, tyre and weather inputs + separate PitNextLap labels
  -> race-grouped train/test split
  -> training-race GroupKFold and model selection
  -> held-out metrics, figures and fitted model pipelines
```

1. **Collect.** Load Race sessions via FastF1 and cache the responses under `data/cache/`. Flatten the timing, tyre, and weather data into one row per driver lap.
2. **Engineer.** Compute pace and tyre features using observations through lap end. Attach the next lap's pit-entry flag separately to create the supervised table.
3. **Split.** Hold out entire races by `RaceId`. The published run uses a 20% holdout and random seed 42.
4. **Compare.** Fit each classifier and its preprocessing in five `GroupKFold` folds on training races. Select the saved model by mean validation average precision.
5. **Evaluate and save.** Refit on all training races, score the models on the holdout, and save the leaderboards, figures, classification report, and fitted pipelines.

### Features and target

| Category | Features | What they capture |
| --- | --- | --- |
| Circuit | `Track` | Differences in strategy across circuits |
| Tyres | `Compound`, `TyreLife`, `FreshTyre`, compound flags | Compound choice, tyre age, and whether the fitted set was new |
| Race state | `LapNumber`, `Stint`, `Position`, `GapToLeader` | Where the driver is in the race and in the running order |
| Pace | `LapTimeSeconds`, `PaceDelta` | Current pace and how it compares with the driver's current stint through that lap |
| Weather | `TrackTemp`, `AirTemp`, `Humidity`, `Rainfall` | Conditions that can shift tyre choice and pit timing |

`GapToLeader` is the number of positions back from the lead, calculated as `max(Position - 1, 0)`. The target `PitNextLap` is 1 when the same driver records a pit entry on the following lap. The supervised table excludes the driver's final observed lap, current pit-in and pit-out laps, and rows missing required fields such as tyre life or position.

### Models and validation

| Model | Role and class weighting |
| --- | --- |
| Logistic Regression | Interpretable linear baseline with `class_weight="balanced"` |
| Random Forest | Bagged trees with `balanced_subsample` weights |
| HistGradientBoosting | Histogram-based boosted trees with `class_weight="balanced"` |
| XGBoost | Boosted trees with `scale_pos_weight` fitted on each training partition |
| RBF SVM | Optional nonlinear model for smaller experiments, disabled in the published run |

Each estimator uses a scikit-learn `Pipeline` and `ColumnTransformer`. Numeric inputs use median imputation and scaling. Categorical inputs use imputation and one-hot encoding. Each fold learns these transformations from its own training races, and the final fitted transformations ship with the saved classifier.

Pit entries are rare. A constant forecast for staying out would be **96.34% accurate** on this holdout. Average precision measures how well the ranking surfaces positive laps and leads the model comparison. ROC-AUC provides a second ranking measure. Precision answers how many pit alerts correspond to an actual entry, and recall answers how many actual entries the model catches. The reports also include F1 and accuracy at 0.5.

The stack uses Python and FastF1 for collection, pandas and NumPy for feature computation, PyArrow for Parquet, scikit-learn and XGBoost for modeling, Matplotlib and seaborn for plots, and PyYAML and joblib for configuration and model storage. [FastF1 project](https://pypi.org/project/fastf1/)

## Run the pipeline

### Install

To get the source, clone the repository.

```bash
git clone https://github.com/RAlmuallim/F1-Next-Lap-Pit-Prediction.git
cd F1-Next-Lap-Pit-Prediction
```

From the repository root, create and activate a Python 3.10+ virtual environment, then install the package. The [benchmark manifest](benchmarks/2023-2024.json) records the versions used for the published results.

```powershell
# Windows PowerShell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e .
```

```bash
# macOS or Linux
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

The install also exposes the `f1-pit-predict` console command. See `python scripts/run_pipeline.py --help` for the command-line options.

### Demo

Use the synthetic demo to check the stack without downloading race sessions.

```bash
python scripts/run_pipeline.py --demo
```

To keep an existing real-data run's artifacts, copy `config.yaml` to `config.demo.yaml` and give `data.processed_path` and all three `outputs` directories separate demo paths. Then run `python scripts/run_pipeline.py --demo --config config.demo.yaml`.

### Real race data

The default run trains on all eligible laps in the configured seasons, 2023 and 2024. Edit [`config.yaml`](config.yaml) to change seasons, feature lists, folds, or enabled models. `--events` limits collection to named grands prix in those seasons.

```bash
python scripts/run_pipeline.py
python scripts/run_pipeline.py --events "Bahrain Grand Prix" "Monaco Grand Prix" "British Grand Prix"
```

Once the FastF1 cache is populated, `--offline` rebuilds features using the cached sessions. `--skip-collect` reuses the configured engineered table when present. Use a table from the intended real-data run when comparing models.

### Longer horizons and alert thresholds

`--horizon k` labels a lap 1 when the driver pits within the next `k` laps (`PitWithin2Laps`, `PitWithin3Laps`). Laps without `k` following laps are dropped. Runs with `k > 1` write to `*_h{k}` data and output paths, so each horizon keeps its own table, reports and models.

```bash
python scripts/run_pipeline.py --offline --horizon 2
python scripts/run_pipeline.py --offline --horizon 3
```

Every run also picks an alert threshold per model: the highest score that reaches `alert_recall` (default 0.9) on out-of-fold predictions from the training races. The held-out leaderboard reports precision, recall and false alerts per race at that threshold.

### Reproduce the matched benchmark

Use the default config and keep all 46 races. With an empty cache, collect race sessions with the first command. With a populated cache, use the second. After a corrected benchmark run, the third command reuses its engineered data.

```bash
python scripts/run_pipeline.py --benchmark-manifest benchmarks/2023-2024.json
python scripts/run_pipeline.py --offline --benchmark-manifest benchmarks/2023-2024.json
python scripts/run_pipeline.py --skip-collect --benchmark-manifest benchmarks/2023-2024.json
```

The benchmark checks the original lap keys and labels and the exact holdout race IDs against the manifest. The verified run rebuilt 51,023 raw laps from 46 cached sessions, and reusing the corrected feature table reproduced the matched metrics.

### Regression tests

```bash
python -m unittest discover -s tests -v
```

The tests cover feature stability when future laps or readings change, stint resets, separation of labels and features, disjoint races, fold-local preprocessing and class weighting, and the CLI.

## Project structure

```text
config.yaml                           Data, features, splits and model settings
pyproject.toml                        Package and console entry point
benchmarks/2023-2024.json              Matched cohort, raw hashes and results
scripts/run_pipeline.py               Pipeline entry point
src/f1_pit_prediction/
  data/collect.py                     FastF1 ingestion and lap-end joins
  data/features.py                    Pace features, labels and row eligibility
  data/demo.py                        Synthetic lap data
  models/train.py                     Preprocessing, validation and training
  models/evaluate.py                  Metrics, plots and reports
  pipeline.py                        Pipeline orchestration
tests/test_point_in_time.py           Regression tests
```

## Outputs

| Artifact | What it contains |
| --- | --- |
| `data/cache/` | Cached FastF1 session data |
| `data/raw/point_in_time/` | Corrected per-race lap tables |
| `data/processed/pit_features_point_in_time.parquet` | Engineered real laps, before optional benchmark filtering |
| `outputs/reports/cv_results.csv` | Training-race cross-validation leaderboard |
| `outputs/reports/test_results.csv` | Held-out race metrics |
| `outputs/reports/report.md` and `outputs/reports/summary.json` | Classification report, metrics, counts, and split metadata |
| `outputs/models/best_model.joblib` | CV-selected estimator with its fitted preprocessing |
| `outputs/figures/` | Plots regenerated by each run. The figures below are from the corrected matched benchmark. |

### Benchmark figures

![Cross-validation ROC-AUC](outputs/figures/cv_roc_auc.png)

![ROC curves on held-out races](outputs/figures/roc_curves.png)

![Held-out test metrics](outputs/figures/test_metrics_heatmap.png)

![Confusion matrix for the XGBoost model selected by cross-validation](outputs/figures/confusion_matrix_best.png)

## Possible extensions

- Add time gaps and Safety Car or Virtual Safety Car status from timestamped observations available by lap end.
- Tune decision thresholds with out-of-fold predictions from training races to match the cost of false alarms and missed stops.
- Tune tree hyperparameters with race-grouped validation and compare sequence models that learn from recent laps.
- Inspect which inputs drive predictions with model explanations and audit failure cases by circuit, weather, and race phase.
- Replay a session one lap at a time to test feature availability and measure latency before evaluating a live alert.

## License

[MIT License](LICENSE).
