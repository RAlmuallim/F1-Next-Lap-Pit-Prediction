# F1 Next-Lap Pit Prediction Using Machine Learning Models

Given the information available when a Formula 1 driver finishes lap *n*, this project estimates the probability they will enter the pits on lap *n+1*. It uses FastF1 race data and compares logistic regression, random forest, histogram gradient boosting, and XGBoost.

## How the validation changed

The original pipeline held out entire grands prix and used `GroupKFold` by race on the training set. That kept laps from the same event out of both sides of a split. It still built features from completed races before splitting them, so an early lap could carry information from later in the same race, even in the holdout.

| Input | Original calculation | Correction |
| --- | --- | --- |
| Pace | `PaceDelta` used the driver's median over the entire stint. | Subtract the expanding median through the current lap, grouped by race, driver, and stint and ordered by lap. The median resets at each stint. |
| Race distance | `RaceProgress` divided the lap number by the completed race's maximum lap. | Remove `RaceProgress` and keep the current `LapNumber`. |
| Weather | The nearest weather observation could come from after the lap ended. | Join the last reading at or before lap end. Missing readings stay missing. |
| Tyres | FastF1 could apply a later tyre correction to the start of a stint. | Count observed pit exits and join the timestamped tyre updates available for that stint by lap end. |
| XGBoost class weight | The negative-to-positive ratio included validation and holdout labels. | Compute the ratio from each fold's training labels, and recompute it from all training races for the final fit. |

The other inputs are track, lap time, compound and tyre age, position, a position-based gap proxy, and weather. Each fold fits its own preprocessing on the training races. The next lap's pit-entry flag supplies the label separately. The supervised table excludes each driver's final lap and rows where the driver is already on a pit-in or pit-out lap.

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

## Run the pipeline

Install the package in a Python 3.10+ environment from the repository root. The benchmark manifest records the versions used for the published results.

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS or Linux
# source .venv/bin/activate
python -m pip install -e .
```

Reproduce the published comparison with the supplied `config.yaml`. With an empty cache, run the first command. With the FastF1 sessions already cached, use the second.

```bash
python scripts/run_pipeline.py --benchmark-manifest benchmarks/2023-2024.json
python scripts/run_pipeline.py --offline --benchmark-manifest benchmarks/2023-2024.json
```

The run rebuilds lap features from FastF1 and checks the benchmark's lap keys, labels, and held-out races. The default command `python scripts/run_pipeline.py` trains on all eligible laps for the configured seasons. After a corrected benchmark run, reuse its engineered data with `--skip-collect --benchmark-manifest benchmarks/2023-2024.json`.

Run the regression tests and synthetic demo with the following commands. The demo writes to the configured paths, so use `--config` with separate output and processed-data paths to keep the race artifacts.

```bash
python -m unittest discover -s tests -v
python scripts/run_pipeline.py --demo
```

The seven tests passed. They cover feature stability when future laps or readings change, stint resets, separation of labels and features, disjoint races, fold-local preprocessing and class weighting, and the CLI. The demo ran separately. The real command rebuilt 51,023 raw laps from 46 cached sessions, and reusing the corrected feature table produced the same matched metrics.

## Outputs

FastF1 caches sessions in `data/cache/`. The collector writes corrected race-level data under `data/raw/point_in_time/`, and the engineered table is saved as `data/processed/pit_features_point_in_time.parquet`. Each run writes leaderboards and a report to `outputs/reports/` and saves the selected preprocessing and classifier together as `outputs/models/best_model.joblib`.

### Benchmark figures

![Cross-validation ROC-AUC](outputs/figures/cv_roc_auc.png)

![ROC curves on held-out races](outputs/figures/roc_curves.png)

![Held-out test metrics](outputs/figures/test_metrics_heatmap.png)

![Confusion matrix for the XGBoost model selected by cross-validation](outputs/figures/confusion_matrix_best.png)

## License

[MIT License](LICENSE).
