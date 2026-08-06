"""Uncertainty quantification.

Two independent routes, because they fail in different ways:

* **Ensemble disagreement.** The spread of a random forest's per-tree
  predictions. Cheap, and it is the signal the active-learning loop consumes.
  It captures epistemic uncertainty (regions of composition space the model has
  not seen) but systematically *under*-estimates total uncertainty because all
  trees share the same training data and feature representation.

* **Quantile regression.** Gradient boosting fitted directly to the 5th and
  95th conditional quantiles of the target. This makes no Gaussian assumption
  and captures heteroscedastic noise, but gives no epistemic signal.

A predicted uncertainty is only worth anything if it is *calibrated*, so both
are checked against realised error rather than presented as-is.

Documented failure mode: quantile regression on the full space
--------------------------------------------------------------
Fitting the 5th/95th quantiles to the *whole* dataset produces a completely
degenerate model: both quantiles predict exactly 0 for every material, giving
zero-width intervals and 0% coverage on the semiconductors that matter.

This is not a bug, it is arithmetic. 96.1% of the target mass sits at exactly
gap = 0, so the unconditional 95th percentile of the target *is* 0; a model
minimising the q=0.95 pinball loss cannot do better than the constant 0 and
never makes a split. The lesson is that quantile regression is the wrong tool
for a target this zero-inflated, and it is reported rather than hidden.

The meaningful question is conditional: *given* that a material has a gap, how
uncertain is its value? So the quantile models are fitted on the gapped subset,
where the target has genuine spread. Use :func:`detect_degenerate_interval` to
assert the full-space failure rather than trusting this note.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from . import config


def forest_prediction_with_std(
    model: Pipeline, x: pd.DataFrame
) -> Tuple[np.ndarray, np.ndarray]:
    """Mean and standard deviation across the trees of a fitted RF pipeline.

    The pipeline's preprocessing steps are applied first, then every estimator
    is evaluated individually so the ensemble spread can be measured.
    """
    forest = model.named_steps["model"]
    if not hasattr(forest, "estimators_"):
        raise TypeError("Expected a fitted forest in pipeline step 'model'")

    x_transformed = x
    for name, step in model.steps[:-1]:
        x_transformed = step.transform(x_transformed)

    per_tree = np.stack([t.predict(x_transformed) for t in forest.estimators_], axis=0)
    return per_tree.mean(axis=0), per_tree.std(axis=0)


def calibration_table(
    y_true: np.ndarray, y_pred: np.ndarray, y_std: np.ndarray, n_bins: int = 10
) -> pd.DataFrame:
    """Bin by predicted uncertainty and compare with realised error.

    A well-calibrated model has ``rmse_in_bin ~= mean_predicted_std``. The ratio
    column makes the direction of miscalibration explicit: > 1 means the model
    is over-confident (real errors exceed the claimed spread).
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    y_std = np.asarray(y_std, dtype=float)

    order = np.argsort(y_std)
    bins = np.array_split(order, n_bins)

    rows = []
    for i, idx in enumerate(bins):
        if len(idx) == 0:
            continue
        err = y_true[idx] - y_pred[idx]
        rmse = float(np.sqrt(np.mean(err ** 2)))
        mean_std = float(np.mean(y_std[idx]))
        rows.append(
            {
                "bin": i,
                "n": int(len(idx)),
                "mean_predicted_std": mean_std,
                "rmse_in_bin": rmse,
                "overconfidence_ratio": rmse / mean_std if mean_std > 0 else np.nan,
            }
        )
    return pd.DataFrame(rows)


def interval_coverage(
    y_true: np.ndarray, lower: np.ndarray, upper: np.ndarray
) -> Dict[str, float]:
    """Empirical coverage and mean width of a prediction interval."""
    y_true = np.asarray(y_true, dtype=float)
    inside = (y_true >= np.asarray(lower)) & (y_true <= np.asarray(upper))
    return {
        "coverage": float(np.mean(inside)),
        "mean_width": float(np.mean(np.asarray(upper) - np.asarray(lower))),
        "n": int(len(y_true)),
    }


def gaussian_interval_coverage(
    y_true: np.ndarray, y_pred: np.ndarray, y_std: np.ndarray, z: float = 1.645
) -> Dict[str, float]:
    """Coverage of a +/- z*sigma interval (z=1.645 -> nominal 90%)."""
    y_pred = np.asarray(y_pred, dtype=float)
    y_std = np.asarray(y_std, dtype=float)
    out = interval_coverage(y_true, y_pred - z * y_std, y_pred + z * y_std)
    out["nominal"] = 0.90 if abs(z - 1.645) < 1e-6 else float("nan")
    return out


def fit_quantile_models(
    x_train: pd.DataFrame,
    y_train: np.ndarray,
    quantiles: Optional[List[float]] = None,
    seed: int = config.RANDOM_SEED,
    max_iter: int = 300,
) -> Dict[float, Pipeline]:
    """Fit one gradient-boosting model per requested conditional quantile."""
    quantiles = quantiles or [0.05, 0.5, 0.95]
    models: Dict[float, Pipeline] = {}
    for q in quantiles:
        pipe = Pipeline(
            [
                ("impute", SimpleImputer(strategy="median")),
                (
                    "model",
                    GradientBoostingRegressor(
                        loss="quantile",
                        alpha=q,
                        n_estimators=max_iter,
                        learning_rate=0.08,
                        max_depth=3,
                        random_state=seed,
                    ),
                ),
            ]
        )
        pipe.fit(x_train, y_train)
        models[q] = pipe
    return models


def quantile_predictions(
    models: Dict[float, Pipeline], x: pd.DataFrame
) -> Dict[float, np.ndarray]:
    return {q: m.predict(x) for q, m in models.items()}


def detect_degenerate_interval(
    lower: np.ndarray, upper: np.ndarray, tol: float = 1e-9
) -> Dict[str, float]:
    """Quantify how often a prediction interval has collapsed to zero width.

    A quantile model on a heavily zero-inflated target can silently return the
    same value for both quantiles, which looks like extremely confident
    prediction but is really the model refusing to split at all. This makes
    that failure explicit and measurable.
    """
    width = np.asarray(upper, dtype=float) - np.asarray(lower, dtype=float)
    return {
        "n": int(len(width)),
        "fraction_zero_width": float(np.mean(np.abs(width) <= tol)),
        "mean_width": float(np.mean(width)),
        "max_width": float(np.max(width)) if len(width) else float("nan"),
        "is_fully_degenerate": bool(np.all(np.abs(width) <= tol)),
    }
