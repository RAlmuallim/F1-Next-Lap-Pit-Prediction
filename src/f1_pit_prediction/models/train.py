"""Model definitions, preprocessing, cross-validation, and training."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import GroupKFold, cross_val_predict, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

from f1_pit_prediction.data.features import target_name

logger = logging.getLogger(__name__)


def _optional_xgb(**kwargs: Any):
    try:
        from xgboost import XGBClassifier

        return XGBClassifier(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.08,
            subsample=0.9,
            colsample_bytree=0.9,
            eval_metric="logloss",
            tree_method="hist",
            **kwargs,
        )
    except ImportError:
        logger.warning("xgboost not installed; skipping XGBoost model")
        return None


def build_preprocessor(
    categorical: list[str],
    numeric: list[str],
) -> ColumnTransformer:
    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )
    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("cat", cat_pipe, categorical),
            ("num", num_pipe, numeric),
        ]
    )


def build_model_zoo(config: dict[str, Any]) -> dict[str, Any]:
    """Return enabled sklearn-compatible estimators keyed by name."""
    enabled = config.get("models", {})
    zoo: dict[str, Any] = {}

    if enabled.get("logistic_regression", {}).get("enabled", True):
        zoo["logistic_regression"] = LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            solver="lbfgs",
        )

    if enabled.get("random_forest", {}).get("enabled", True):
        zoo["random_forest"] = RandomForestClassifier(
            n_estimators=300,
            max_depth=12,
            min_samples_leaf=5,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=config["split"]["random_state"],
        )

    if enabled.get("hist_gradient_boosting", {}).get("enabled", True):
        zoo["hist_gradient_boosting"] = HistGradientBoostingClassifier(
            max_depth=6,
            learning_rate=0.08,
            max_iter=200,
            class_weight="balanced",
            random_state=config["split"]["random_state"],
        )

    if enabled.get("xgboost", {}).get("enabled", True):
        xgb = _optional_xgb(
            random_state=config["split"]["random_state"],
            n_jobs=-1,
        )
        if xgb is not None:
            zoo["xgboost"] = xgb

    if enabled.get("svm", {}).get("enabled", False):
        zoo["svm"] = SVC(
            kernel="rbf",
            probability=True,
            class_weight="balanced",
            random_state=config["split"]["random_state"],
        )

    return zoo


def prepare_xy(
    df: pd.DataFrame,
    config: dict[str, Any],
) -> tuple[pd.DataFrame, pd.Series, pd.Series, list[str], list[str]]:
    target = target_name(config.get("horizon", 1))
    excluded = {target, "PitNextLap", "PitInThisLap", "IsPitOutLap", "RaceProgress"}
    categorical = [c for c in config["features"]["categorical"] if c in df.columns and c not in excluded]
    numeric = [c for c in config["features"]["numeric"] if c in df.columns and c not in excluded]
    feature_cols = categorical + numeric

    X = df[feature_cols].copy()
    # OneHotEncoder expects strings for categoricals
    for col in categorical:
        if X[col].dtype == bool:
            X[col] = X[col].astype(str)
        else:
            X[col] = X[col].astype("string").fillna("MISSING")

    y = df[target].astype(int)
    groups = df[config["split"]["group_by"]]
    return X, y, groups, categorical, numeric


def group_train_test_split(
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    test_size: float,
    random_state: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series, pd.Series]:
    """Hold out whole races for the test set (no leakage across laps of same race)."""
    rng = np.random.default_rng(random_state)
    unique_groups = np.array(sorted(groups.unique()))
    rng.shuffle(unique_groups)
    n_test = max(1, int(round(len(unique_groups) * test_size)))
    test_groups = set(unique_groups[:n_test])
    test_mask = groups.isin(test_groups)
    return (
        X.loc[~test_mask],
        X.loc[test_mask],
        y.loc[~test_mask],
        y.loc[test_mask],
        groups.loc[~test_mask],
        groups.loc[test_mask],
    )


SCORING = {
    "average_precision": "average_precision",
    "roc_auc": "roc_auc",
    "f1": "f1",
    "precision": "precision",
    "recall": "recall",
    "accuracy": "accuracy",
}


class _XGBPipeline(Pipeline):
    def fit(self, X: pd.DataFrame, y: pd.Series, **params: Any) -> Pipeline:
        # scikit-learn clones the pipeline and supplies only training labels to fit.
        positives = int(y.sum())
        negatives = len(y) - positives
        weight = negatives / positives if positives else 1.0
        self.set_params(model__scale_pos_weight=weight)
        return super().fit(X, y, **params)


def _make_pipeline(estimator: Any, preprocessor: ColumnTransformer) -> Pipeline:
    pipeline_type = (
        _XGBPipeline if "scale_pos_weight" in estimator.get_params(deep=False) else Pipeline
    )
    return pipeline_type([("preprocess", preprocessor), ("model", estimator)])


def alert_threshold(y: pd.Series, proba: np.ndarray, recall: float) -> float:
    """Highest threshold whose recall on ``proba`` is at least ``recall``."""
    _, recalls, thresholds = precision_recall_curve(y, proba)
    return float(thresholds[recalls[:-1] >= recall].max())


def cross_validate_model(
    name: str,
    estimator: Any,
    preprocessor: ColumnTransformer,
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    n_splits: int,
    alert_recall: float = 0.9,
) -> dict[str, float]:
    pipe = _make_pipeline(estimator, preprocessor)
    n_unique = groups.nunique()
    splits = min(n_splits, n_unique)
    if splits < 2:
        raise ValueError("Need at least 2 race groups for GroupKFold CV")

    cv = GroupKFold(n_splits=splits)
    scores = cross_validate(
        pipe,
        X,
        y,
        groups=groups,
        cv=cv,
        scoring=SCORING,
        n_jobs=-1,
        return_train_score=False,
    )

    # Out-of-fold probabilities set the alert threshold without touching held-out races.
    oof = cross_val_predict(pipe, X, y, groups=groups, cv=cv, method="predict_proba", n_jobs=-1)[:, 1]
    summary = {"model": name, "cv_splits": splits, "alert_threshold": alert_threshold(y, oof, alert_recall)}
    for key, values in scores.items():
        if key.startswith("test_"):
            metric = key.replace("test_", "")
            summary[f"cv_{metric}_mean"] = float(np.mean(values))
            summary[f"cv_{metric}_std"] = float(np.std(values))
    return summary


def fit_pipeline(
    estimator: Any,
    preprocessor: ColumnTransformer,
    X: pd.DataFrame,
    y: pd.Series,
) -> Pipeline:
    pipe = _make_pipeline(estimator, preprocessor)
    pipe.fit(X, y)
    return pipe


def run_experiment(
    df: pd.DataFrame,
    config: dict[str, Any],
) -> dict[str, Any]:
    """
    Full train workflow: group split → CV comparison → refit on train → test metrics.
    """
    from f1_pit_prediction.models.evaluate import evaluate_on_test

    X, y, groups, categorical, numeric = prepare_xy(df, config)
    pos = int(y.sum())
    logger.info(
        "Dataset: %d rows | positives (pit next lap): %d (%.2f%%)",
        len(y),
        pos,
        100 * pos / len(y) if len(y) else 0,
    )

    X_train, X_test, y_train, y_test, g_train, g_test = group_train_test_split(
        X,
        y,
        groups,
        test_size=config["split"]["test_size"],
        random_state=config["split"]["random_state"],
    )

    zoo = build_model_zoo(config)
    cv_rows: list[dict[str, float]] = []
    test_rows: list[dict[str, float]] = []
    fitted: dict[str, Pipeline] = {}

    for name, estimator in zoo.items():
        logger.info("Cross-validating %s ...", name)
        # Fresh preprocessor per model (fitted inside each CV fold / final fit)
        pre = build_preprocessor(categorical, numeric)
        cv_summary = cross_validate_model(
            name,
            estimator,
            pre,
            X_train,
            y_train,
            g_train,
            n_splits=config["cv"]["n_splits"],
            alert_recall=config.get("alert_recall", 0.9),
        )
        cv_rows.append(cv_summary)

        logger.info("Fitting %s on full train set ...", name)
        pre_final = build_preprocessor(categorical, numeric)
        # cross_validate fits clones, leaving this estimator unfitted.
        pipe = fit_pipeline(estimator, pre_final, X_train, y_train)
        fitted[name] = pipe
        test_rows.append(
            evaluate_on_test(name, pipe, X_test, y_test, cv_summary["alert_threshold"], g_test)
        )

    cv_df = pd.DataFrame(cv_rows).sort_values("cv_average_precision_mean", ascending=False)
    test_df = pd.DataFrame(test_rows).sort_values("test_average_precision", ascending=False)

    return {
        "cv_results": cv_df,
        "test_results": test_df,
        "fitted_models": fitted,
        "feature_lists": {"categorical": categorical, "numeric": numeric},
        "split_info": {
            "n_train": len(X_train),
            "n_test": len(X_test),
            "train_races": int(g_train.nunique()),
            "test_races": int(g_test.nunique()),
            "test_race_ids": sorted(g_test.unique().tolist()),
            "train_positives": int(y_train.sum()),
            "test_positives": int(y_test.sum()),
            "positive_rate_train": float(y_train.mean()),
            "positive_rate_test": float(y_test.mean()),
        },
        "X_test": X_test,
        "y_test": y_test,
    }
