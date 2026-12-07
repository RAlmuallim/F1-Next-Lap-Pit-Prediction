"""Lap-history experiment: does the order of recent laps improve pit prediction?

Every model gets the same rows and the same preprocessed matrix: the baseline
context features, a pace trend, and a five-lap window (oldest -> current lap) of
pace delta, tyre age and a missing-history flag. Windows stay within one
driver, race and stint and use only laps completed by the end of lap n.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from torch import nn

from f1_pit_prediction.data.features import build_lap_features

WINDOW = 5
STEP_FEATURES = ["PaceDelta", "TyreLife"]
STINT = ["RaceId", "Driver", "Stint"]
KEYS = ["RaceId", "Driver", "LapNumber"]


def seq_columns() -> list[str]:
    """Window columns, oldest step first, each step = (*STEP_FEATURES, Missing)."""
    return [f"{f}_lag{k}" for k in range(WINDOW - 1, -1, -1) for f in [*STEP_FEATURES, "Missing"]]


def history_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Return KEYS + window columns + PaceTrend for every lap in ``raw``."""
    laps = build_lap_features(raw)[[*KEYS, "Stint", *STEP_FEATURES]]
    out = laps[KEYS].copy()
    for k in range(WINDOW):
        prev = laps[[*STINT, "LapNumber", *STEP_FEATURES]].copy()
        prev["LapNumber"] += k  # lap n-k lines up with lap n
        lagged = laps[[*STINT, "LapNumber"]].merge(prev, on=[*STINT, "LapNumber"], how="left")
        for f in STEP_FEATURES:
            out[f"{f}_lag{k}"] = lagged[f].to_numpy()
        out[f"Missing_lag{k}"] = lagged["PaceDelta"].isna().astype(int).to_numpy()

    # Least-squares slope of pace delta over the available window laps (s/lap).
    pace = np.column_stack([out[f"PaceDelta_lag{k}"] for k in range(WINDOW - 1, -1, -1)])
    t = np.where(np.isnan(pace), np.nan, np.arange(WINDOW, dtype=float))
    with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # rows with no pace history
        dt = t - np.nanmean(t, axis=1, keepdims=True)
        dp = pace - np.nanmean(pace, axis=1, keepdims=True)
        out["PaceTrend"] = np.nansum(dt * dp, axis=1) / np.nansum(dt * dt, axis=1)
    return out


# --- Models -----------------------------------------------------------------


class _Net(nn.Module):
    def __init__(self, kind: str, n_ctx: int, n_step: int, hidden: int = 32):
        super().__init__()
        self.kind = kind
        if kind == "mlp":
            d = n_ctx + n_step * WINDOW
            self.body = nn.Sequential(nn.Linear(d, 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, 64), nn.ReLU())
            self.head = nn.Linear(64, 1)
            return
        if kind == "gru":
            self.seq = nn.GRU(n_step, hidden, batch_first=True)
        else:  # causal TCN: left-padded dilated convs, receptive field 7 >= WINDOW
            self.conv1 = nn.Conv1d(n_step, hidden, 3, dilation=1)
            self.conv2 = nn.Conv1d(hidden, hidden, 3, dilation=2)
        self.head = nn.Sequential(nn.Linear(hidden + n_ctx, 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, 1))

    def forward(self, ctx: torch.Tensor, seq: torch.Tensor) -> torch.Tensor:
        if self.kind == "mlp":
            return self.head(self.body(torch.cat([ctx, seq.flatten(1)], 1))).squeeze(1)
        if self.kind == "gru":
            _, h = self.seq(seq)
            summary = h[-1]
        else:
            x = seq.transpose(1, 2)
            x = torch.relu(self.conv1(nn.functional.pad(x, (2, 0))))
            x = torch.relu(self.conv2(nn.functional.pad(x, (4, 0))))
            summary = x[:, :, -1]
        return self.head(torch.cat([summary, ctx], 1)).squeeze(1)


def _split(X: np.ndarray, n_step: int) -> tuple[torch.Tensor, torch.Tensor]:
    n_seq = n_step * WINDOW
    ctx = torch.tensor(X[:, :-n_seq], dtype=torch.float32)
    seq = torch.tensor(X[:, -n_seq:], dtype=torch.float32).reshape(len(X), WINDOW, n_step)
    return ctx, seq


def _fit_net(kind, X, y, groups, seed, n_step, epochs=40, patience=6):
    """Train with early stopping on a whole-race validation split of the training races."""
    torch.manual_seed(seed)
    tr, va = next(GroupShuffleSplit(1, test_size=0.2, random_state=seed).split(X, y, groups))
    ctx, seq = _split(X, n_step)
    yt = torch.tensor(y, dtype=torch.float32)
    net = _Net(kind, ctx.shape[1], n_step)
    pos = y[tr].sum()
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((len(tr) - pos) / pos))
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    rng = np.random.default_rng(seed)
    best, best_state, bad = -1.0, None, 0
    for _ in range(epochs):
        net.train()
        for b in np.array_split(rng.permutation(tr), max(1, len(tr) // 256)):
            opt.zero_grad()
            loss_fn(net(ctx[b], seq[b]), yt[b]).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            ap = average_precision_score(y[va], net(ctx[va], seq[va]).numpy())
        if ap > best:
            best, best_state, bad = ap, {k: v.clone() for k, v in net.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(best_state)
    net.eval()
    return net


def fit_predict(kind, X_tr, y_tr, g_tr, X_te, seed, n_step=len(STEP_FEATURES) + 1):
    """Fit one model on preprocessed training rows and return test probabilities."""
    if kind == "hgb":
        # Same hyperparameters as the published HistGB baseline.
        model = HistGradientBoostingClassifier(
            max_depth=6, learning_rate=0.08, max_iter=200, class_weight="balanced", random_state=seed
        )
        return model.fit(X_tr, y_tr).predict_proba(X_te)[:, 1]
    net = _fit_net(kind, X_tr, y_tr, g_tr, seed, n_step)
    with torch.no_grad():
        return torch.sigmoid(net(*_split(X_te, n_step))).numpy()


# --- Evaluation -------------------------------------------------------------


def threshold_for_budget(proba, y, groups, budget: float) -> float:
    """Lowest threshold whose false alerts per race stay within ``budget``."""
    neg = np.sort(proba[y == 0])[::-1]
    k = int(budget * pd.Series(groups).nunique())
    return float(neg[k]) if k < len(neg) else -np.inf


def alert_metrics(proba, y, groups, thr) -> tuple[float, float]:
    alert = proba > thr
    recall = float(alert[y == 1].mean())
    false_per_race = float((alert & (y == 0)).sum() / pd.Series(groups).nunique())
    return recall, false_per_race


def evaluate(kind, make_pre, X_tr, y_tr, g_tr, X_te, y_te, g_te, seed, budget, n_splits=5):
    """Out-of-fold CV on training races picks the alert threshold; then refit and score the holdout."""
    oof = np.zeros(len(y_tr))
    for tr, va in GroupKFold(n_splits).split(X_tr, y_tr, g_tr):
        pre = make_pre().fit(X_tr.iloc[tr])
        oof[va] = fit_predict(
            kind, pre.transform(X_tr.iloc[tr]), y_tr[tr], g_tr[tr], pre.transform(X_tr.iloc[va]), seed
        )
    thr = threshold_for_budget(oof, y_tr, g_tr, budget)
    pre = make_pre().fit(X_tr)
    proba = fit_predict(kind, pre.transform(X_tr), y_tr, g_tr, pre.transform(X_te), seed)
    recall, fa = alert_metrics(proba, y_te, g_te, thr)
    # Diagnostic only: recall if the holdout's own threshold hit the budget exactly.
    oracle, _ = alert_metrics(proba, y_te, g_te, threshold_for_budget(proba, y_te, g_te, budget))
    return {
        "cv_ap": average_precision_score(y_tr, oof),
        "test_ap": average_precision_score(y_te, proba),
        "test_roc_auc": roc_auc_score(y_te, proba),
        "test_recall_at_budget": recall,
        "test_false_alerts_per_race": fa,
        "test_recall_at_exact_budget": oracle,
    }
