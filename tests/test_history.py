import unittest

import numpy as np
import pandas as pd

from f1_pit_prediction.history import history_features


def raw_laps(n=12):
    return pd.DataFrame({
        "RaceId": "race", "Driver": "driver", "Track": "track",
        "LapNumber": range(1, n + 1),
        "Stint": [1] * 7 + [2] * (n - 7),
        "LapTimeSeconds": 90 + np.arange(n) * 0.3,
        "Position": 2, "Compound": "SOFT",
        "TyreLife": list(range(1, 8)) + list(range(1, n - 6)),
        "FreshTyre": True, "Rainfall": False,
        "TrackTemp": 30.0, "AirTemp": 22.0, "Humidity": 60.0,
        "PitInThisLap": 0, "IsPitOutLap": 0, "TrackStatus": "1",
        "LapEndSeconds": np.cumsum(90 + np.arange(n) * 0.3),
    })


class HistoryWindowTest(unittest.TestCase):
    def test_future_laps_cannot_change_the_window(self):
        raw = raw_laps()
        full = history_features(raw).set_index("LapNumber")
        for n in range(1, len(raw)):
            changed = raw.copy()
            future = changed["LapNumber"] > n
            changed.loc[future, "LapTimeSeconds"] = 999.0
            changed.loc[future, "TyreLife"] = 99
            truncated = history_features(raw[~future]).set_index("LapNumber")
            for other in (history_features(changed).set_index("LapNumber"), truncated):
                pd.testing.assert_frame_equal(full.loc[:n], other.loc[:n])

    def test_window_stays_in_stint_and_flags_padding(self):
        h = history_features(raw_laps()).set_index("LapNumber")
        # Lap 9 is the 2nd lap of stint 2: lags 2+ would cross into stint 1.
        self.assertEqual(h.loc[9, ["Missing_lag0", "Missing_lag1", "Missing_lag2", "Missing_lag4"]].tolist(), [0, 0, 1, 1])
        self.assertTrue(np.isnan(h.loc[9, "TyreLife_lag2"]))
        self.assertEqual(h.loc[9, "TyreLife_lag1"], 1)
        self.assertEqual(h.loc[5, "TyreLife_lag4"], 1)


if __name__ == "__main__":
    unittest.main()
