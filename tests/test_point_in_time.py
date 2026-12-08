from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.model_selection import cross_validate

from f1_pit_prediction.data.collect import _tyres_at_laps, _weather_at_laps
from f1_pit_prediction.data.features import build_lap_features, engineer_features
from f1_pit_prediction.models.train import alert_threshold, group_train_test_split, prepare_xy, run_experiment
from f1_pit_prediction.utils.config import load_config


def lap_rows():
    return pd.DataFrame({
        "RaceId": ["race"] * 6,
        "Driver": ["driver"] * 6,
        "Track": ["track"] * 6,
        "LapNumber": [1, 2, 3, 4, 5, 6],
        "Stint": [1, 1, 1, 2, 2, 2],
        "LapTimeSeconds": [90, 94, 92, 100, 106, 102],
        "LapEndSeconds": [90, 184, 276, 376, 482, 584],
        "TrackStatus": ["1", "1", "14", "4", "1", "16"],
        "Position": [2] * 6,
        "Compound": ["SOFT"] * 3 + ["HARD"] * 3,
        "TyreLife": [1, 2, 3] * 2,
        "FreshTyre": [True] * 6,
        "Rainfall": [False] * 6,
        "TrackTemp": [30.0] * 6,
        "AirTemp": [22.0] * 6,
        "Humidity": [60.0] * 6,
        "PitInThisLap": [0, 0, 1, 0, 0, 0],
        "IsPitOutLap": [0, 0, 0, 1, 0, 0],
    })


class LapFeatureTest(unittest.TestCase):
    def test_features_are_stable_before_the_next_lap_or_label_exists(self):
        raw = lap_rows()
        # Lap 2 has no next-lap label in this prefix.
        prefix = raw.iloc[:2].drop(columns=["PitInThisLap", "IsPitOutLap"])
        config = load_config()
        columns = config["features"]["categorical"] + config["features"]["numeric"]
        expected = build_lap_features(prefix)[columns]

        extended = raw.copy()
        extended.loc[2:, "LapTimeSeconds"] = [200, 201, 202, 203]
        extended.loc[2:, "PitInThisLap"] = 0
        for candidate in (raw, extended):
            actual = build_lap_features(candidate).iloc[:2][columns]
            pd.testing.assert_frame_equal(actual, expected)

    def test_pace_uses_current_lap_and_resets_for_each_driver_stint_and_race(self):
        raw = lap_rows()
        other_driver = raw.assign(Driver="other", LapTimeSeconds=200)
        other_race = raw.assign(RaceId="previous", LapTimeSeconds=300)
        mixed = pd.concat([raw, other_driver, other_race]).sample(frac=1, random_state=7)
        result = build_lap_features(mixed)
        original = result[result.RaceId.eq("race") & result.Driver.eq("driver")]
        self.assertEqual(original.PaceDelta.tolist(), [0, 2, 0, 0, 3, 0])
        self.assertTrue(result.loc[result.LapNumber.eq(1), "PaceDelta"].eq(0).all())

    def test_gaps_use_only_crossings_seen_by_lap_end(self):
        raw = pd.concat([
            lap_rows().iloc[:3].assign(Driver=name, LapEndSeconds=times)
            for name, times in [("A", [90, 180, 270]), ("B", [92, 183, 275]), ("C", [200, 270, 380])]
        ])
        result = build_lap_features(raw).set_index(["Driver", "LapNumber"])
        self.assertEqual(result.loc[("B", 2), "GapAhead"], 3)
        self.assertTrue(np.isnan(result.loc[("A", 2), "GapAhead"]))
        # Gap behind comes from the previous lap, once the car behind has crossed it.
        self.assertEqual(result.loc[("A", 2), "GapBehind"], 2)
        self.assertTrue(np.isnan(result.loc[("B", 2), "GapBehind"]))  # C crosses lap 1 at 200 > 183
        self.assertEqual(result.loc[("B", 3), "GapBehind"], 270 - 183)
        self.assertTrue(np.isnan(result.loc[("C", 2), "GapBehind"]))

    def test_status_flags(self):
        result = build_lap_features(lap_rows())
        self.assertEqual(result.SafetyCar.tolist(), [0, 0, 1, 1, 0, 0])
        self.assertEqual(result.VSC.tolist(), [0, 0, 0, 0, 0, 1])

    def test_next_lap_label_and_pit_lap_eligibility(self):
        features = engineer_features(lap_rows())
        self.assertEqual(features.LapNumber.tolist(), [1, 2, 5])
        self.assertEqual(features.PitNextLap.tolist(), [0, 1, 0])
        config = load_config()
        config["features"]["numeric"].extend(["PitNextLap", "PitInThisLap", "IsPitOutLap"])
        X, _, _, _, _ = prepare_xy(features, config)
        self.assertTrue({"PitNextLap", "RaceProgress", "PitInThisLap", "IsPitOutLap"}.isdisjoint(X))

    def test_horizon_label_needs_every_following_lap(self):
        features = engineer_features(lap_rows(), horizon=2)
        # Lap 5 has only one following lap, so it is dropped.
        self.assertEqual(features.LapNumber.tolist(), [1, 2])
        self.assertEqual(features.PitWithin2Laps.tolist(), [1, 1])
        self.assertNotIn("PitNextLap", features)

    def test_alert_threshold_reaches_target_recall(self):
        y = pd.Series([0, 1, 0, 1, 1, 0, 1])
        proba = np.array([0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.9])
        self.assertEqual(alert_threshold(y, proba, 0.75), 0.4)
        self.assertEqual(alert_threshold(y, proba, 0.9), 0.2)

    def test_weather_uses_readings_available_at_lap_end(self):
        laps = pd.DataFrame({"Time": pd.to_timedelta([19, 5, 10, None], unit="s")})
        readings = pd.DataFrame({
            "Time": pd.to_timedelta([10, 20], unit="s"),
            "TrackTemp": [30.0, 31.0],
            "AirTemp": [20.0, 21.0],
            "Humidity": [70.0, 71.0],
            "Rainfall": [False, True],
        })
        result = _weather_at_laps(laps, readings)
        pd.testing.assert_frame_equal(result, _weather_at_laps(laps, readings.iloc[:1]))
        self.assertEqual(result.TrackTemp.iloc[[0, 2]].tolist(), [30.0, 30.0])
        self.assertTrue(result.loc[[1, 3], "Rainfall"].isna().all())

    def test_tyre_corrections_take_effect_only_after_their_timestamp(self):
        laps = pd.DataFrame({
            "DriverNumber": ["1"] * 4,
            "LapNumber": [1, 2, 3, 4],
            "Time": pd.to_timedelta([10, 20, 30, 40], unit="s"),
            "PitOutTime": pd.to_timedelta([5, None, None, 35], unit="s"),
        })
        updates = pd.DataFrame({
            "Driver": ["1"] * 3,
            "Stint": [0, 0, 1],
            "Time": pd.to_timedelta([8, 25, 37], unit="s"),
            "Compound": ["SOFT", "MEDIUM", "HARD"],
            "StartLaps": [2.0, np.nan, 0.0],
            "New": [False, None, True],
        })
        result = _tyres_at_laps(laps, updates)
        prefix = _tyres_at_laps(laps.iloc[:2], updates.iloc[:1])
        pd.testing.assert_frame_equal(result.iloc[:2], prefix)
        self.assertEqual(result.Compound.tolist(), ["SOFT", "SOFT", "MEDIUM", "HARD"])
        self.assertEqual(result.Stint.tolist(), [1, 1, 1, 2])
        self.assertEqual(result.TyreLife.tolist(), [3.0, 4.0, 5.0, 1.0])


class ValidationTest(unittest.TestCase):
    def test_xgboost_receives_only_fold_training_labels_and_final_training_labels(self):
        from xgboost import XGBClassifier

        frame = pd.DataFrame([
            {"RaceId": f"race_{group}", "Track": f"track_{group}", "LapNumber": lap,
             "PitNextLap": int(lap <= group % 4 + 1)}
            for group in range(8)
            for lap in range(1, 11)
        ])
        config = load_config()
        X, y, groups, _, _ = prepare_xy(frame, config)
        _, _, y_train, y_test, g_train, g_test = group_train_test_split(
            X, y, groups, config["split"]["test_size"], config["split"]["random_state"]
        )
        self.assertTrue(set(g_train).isdisjoint(g_test))
        self.assertEqual(set(g_train) | set(g_test), set(groups))

        def inspect_folds(pipe, X_cv, y_cv, **kwargs):
            result = cross_validate(
                pipe, X_cv, y_cv,
                **dict(kwargs, n_jobs=1, return_estimator=True, return_indices=True),
            )
            inner_groups = kwargs["groups"]
            self.assertTrue(set(inner_groups).isdisjoint(g_test))
            for fit, valid, fitted in zip(
                result["indices"]["train"], result["indices"]["test"], result["estimator"]
            ):
                self.assertTrue(set(inner_groups.iloc[fit]).isdisjoint(inner_groups.iloc[valid]))
                labels = y_cv.iloc[fit]
                weight = (len(labels) - labels.sum()) / labels.sum()
                self.assertAlmostEqual(fitted["model"].get_params()["scale_pos_weight"], weight)
                cat_encoder = fitted["preprocess"].named_transformers_["cat"]["onehot"]
                self.assertEqual(set(cat_encoder.categories_[0]), set(X_cv.Track.iloc[fit]))
            return result

        changed = frame.copy()
        changed.loc[y_test.index, "PitNextLap"] = 1 - y_test
        expected = (len(y_train) - y_train.sum()) / y_train.sum()
        for candidate in (frame, changed):
            with (
                patch("f1_pit_prediction.models.train.cross_validate", side_effect=inspect_folds),
                patch("f1_pit_prediction.models.train.build_model_zoo", return_value={
                    "xgboost": XGBClassifier(n_estimators=2, max_depth=2, n_jobs=1)
                }),
            ):
                fit = run_experiment(candidate, config)["fitted_models"]["xgboost"]
            self.assertAlmostEqual(fit["model"].get_params()["scale_pos_weight"], expected)

    def test_documented_cli_exposes_offline_and_demo_modes(self):
        root = Path(__file__).resolve().parents[1]
        result = subprocess.run(
            [sys.executable, "scripts/run_pipeline.py", "--help"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        )
        self.assertIn("--offline", result.stdout)
        self.assertIn("--demo", result.stdout)


if __name__ == "__main__":
    unittest.main()
