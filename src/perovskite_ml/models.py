"""Models, splitting protocol and evaluation.

Methodology commitments (enforced here, tested in tests/test_no_leakage.py):

* One held-out test set, split once with a fixed seed, never used for any
  model or hyper-parameter choice.
* All cross-validation runs on the training partition only.
* Every preprocessing step (imputation, scaling) lives inside an sklearn
  ``Pipeline`` so it is re-fitted within each CV fold. Fitting a scaler on the
  full matrix before splitting is the classic silent leak; it cannot happen
  here because no transformer is ever fitted outside a Pipeline.

Evaluation commitment
---------------------
96.1% of this dataset is metallic (gap = 0). A regressor that predicts 0
everywhere therefore attains a deceptively good global R^2 while being
completely useless for screening. Every regression result is consequently
reported **stratified**: globally, on the metallic rows, and on the gapped rows
-- the last being the number that actually decides whether a material lands in
the 1.5-3.0 eV window.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from . import config


# --------------------------------------------------------------------------
# Splitting
# --------------------------------------------------------------------------
def split_indices(
    n: int, stratify: Optional[Sequence] = None, seed: int = config.RANDOM_SEED
) -> Tuple[np.ndarray, np.ndarray]:
    """Single held-out split. Stratified on metal/non-metal when provided.

    Stratification matters here: with 3.9% gapped materials an unstratified
    split can hand the test set a badly unrepresentative number of them.
    """
    idx = np.arange(n)
    return train_test_split(
        idx,
        test_size=config.TEST_FRACTION,
        random_state=seed,
        stratify=stratify,
    )


# --------------------------------------------------------------------------
# Model zoo
# --------------------------------------------------------------------------
def make_regressor(name: str, seed: int = config.RANDOM_SEED) -> Pipeline:
    """Build a regression pipeline. Imputation/scaling are always inside."""
    impute = ("impute", SimpleImputer(strategy="median"))

    if name == "dummy":
        return Pipeline([impute, ("model", DummyRegressor(strategy="mean"))])
    if name == "ridge":
        return Pipeline(
            [impute, ("scale", StandardScaler()), ("model", Ridge(alpha=1.0, random_state=seed))]
        )
    if name == "random_forest":
        return Pipeline(
            [
                impute,
                (
                    "model",
                    RandomForestRegressor(
                        n_estimators=300,
                        min_samples_leaf=1,
                        n_jobs=-1,
                        random_state=seed,
                    ),
                ),
            ]
        )
    if name == "gradient_boosting":
        return Pipeline(
            [
                impute,
                (
                    "model",
                    HistGradientBoostingRegressor(
                        max_iter=400,
                        learning_rate=0.08,
                        max_leaf_nodes=31,
                        early_stopping=False,
                        random_state=seed,
                    ),
                ),
            ]
        )
    raise ValueError("Unknown regressor: {}".format(name))


def make_classifier(name: str, seed: int = config.RANDOM_SEED) -> Pipeline:
    impute = ("impute", SimpleImputer(strategy="median"))

    if name == "dummy":
        return Pipeline([impute, ("model", DummyClassifier(strategy="prior"))])
    if name == "logistic":
        return Pipeline(
            [
                impute,
                ("scale", StandardScaler()),
                (
                    "model",
                    LogisticRegression(
                        max_iter=2000, class_weight="balanced", random_state=seed
                    ),
                ),
            ]
        )
    if name == "random_forest":
        return Pipeline(
            [
                impute,
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=300,
                        class_weight="balanced_subsample",
                        n_jobs=-1,
                        random_state=seed,
                    ),
                ),
            ]
        )
    if name == "gradient_boosting":
        return Pipeline(
            [
                impute,
                (
                    "model",
                    HistGradientBoostingClassifier(
                        max_iter=400,
                        learning_rate=0.08,
                        early_stopping=False,
                        random_state=seed,
                    ),
                ),
            ]
        )
    raise ValueError("Unknown classifier: {}".format(name))


REGRESSORS = ["dummy", "ridge", "random_forest", "gradient_boosting"]
CLASSIFIERS = ["dummy", "logistic", "random_forest", "gradient_boosting"]


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if len(y_true) == 0:
        return {"n": 0, "mae": float("nan"), "rmse": float("nan"), "r2": float("nan")}
    return {
        "n": int(len(y_true)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        # R^2 is undefined for a single point or a constant target
        "r2": float(r2_score(y_true, y_pred)) if len(y_true) > 1 and np.ptp(y_true) > 0 else float("nan"),
    }


def stratified_regression_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, is_metal: np.ndarray
) -> Dict[str, float]:
    """Global metrics plus a breakdown over metallic and gapped rows."""
    is_metal = np.asarray(is_metal, dtype=bool)
    out = {}
    for key, value in regression_metrics(y_true, y_pred).items():
        out["all_" + str(key)] = value
    for key, value in regression_metrics(y_true[~is_metal], y_pred[~is_metal]).items():
        out["gapped_" + str(key)] = value
    for key, value in regression_metrics(y_true[is_metal], y_pred[is_metal]).items():
        out["metallic_" + str(key)] = value
    return out


def classification_metrics(
    y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5
) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=int)
    y_pred = (np.asarray(y_prob) >= threshold).astype(int)
    base_rate = float(np.mean(y_true))
    ap = float(average_precision_score(y_true, y_prob))
    return {
        "n": int(len(y_true)),
        "positive_rate": base_rate,
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": ap,
        # How many times better than random guessing the ranking is. With a
        # 3.9% base rate, PR-AUC alone is hard to interpret without this.
        "pr_auc_lift": ap / base_rate if base_rate > 0 else float("nan"),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
    }


# --------------------------------------------------------------------------
# Experiments
# --------------------------------------------------------------------------
def evaluate_regressors(
    x: pd.DataFrame,
    y: np.ndarray,
    is_metal: np.ndarray,
    feature_groups: Dict[str, List[str]],
    model_names: Optional[List[str]] = None,
    seed: int = config.RANDOM_SEED,
) -> pd.DataFrame:
    """Feature-set x model grid on a single held-out split.

    This is the ablation that answers the project's central question: do the
    hand-derived physical descriptors add anything on top of Magpie?
    """
    model_names = model_names or REGRESSORS
    train_idx, test_idx = split_indices(len(x), stratify=is_metal, seed=seed)

    rows = []
    for group_name, cols in feature_groups.items():
        x_tr = x.iloc[train_idx][cols]
        x_te = x.iloc[test_idx][cols]
        y_tr, y_te = y[train_idx], y[test_idx]
        metal_te = is_metal[test_idx]

        for model_name in model_names:
            model = make_regressor(model_name, seed=seed)
            model.fit(x_tr, y_tr)
            pred = model.predict(x_te)
            record = {
                "feature_set": group_name,
                "n_features": len(cols),
                "model": model_name,
            }
            record.update(stratified_regression_metrics(y_te, pred, metal_te))
            rows.append(record)

    return pd.DataFrame(rows)


def cross_validate_regressor(
    x: pd.DataFrame,
    y: np.ndarray,
    is_metal: np.ndarray,
    model_name: str,
    cols: List[str],
    n_splits: int = config.CV_FOLDS,
    seed: int = config.RANDOM_SEED,
) -> pd.DataFrame:
    """K-fold CV **within the training partition only**."""
    train_idx, _ = split_indices(len(x), stratify=is_metal, seed=seed)
    x_tr = x.iloc[train_idx][cols].reset_index(drop=True)
    y_tr = y[train_idx]
    metal_tr = is_metal[train_idx]

    kf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    rows = []
    for fold, (a, b) in enumerate(kf.split(x_tr, metal_tr)):
        model = make_regressor(model_name, seed=seed)
        model.fit(x_tr.iloc[a], y_tr[a])
        pred = model.predict(x_tr.iloc[b])
        record = {"fold": fold, "model": model_name}
        record.update(stratified_regression_metrics(y_tr[b], pred, metal_tr[b]))
        rows.append(record)
    return pd.DataFrame(rows)


def evaluate_classifiers(
    x: pd.DataFrame,
    y_binary: np.ndarray,
    feature_groups: Dict[str, List[str]],
    model_names: Optional[List[str]] = None,
    seed: int = config.RANDOM_SEED,
) -> pd.DataFrame:
    """Metal vs semiconductor. Ranked by PR-AUC because positives are rare."""
    model_names = model_names or CLASSIFIERS
    train_idx, test_idx = split_indices(len(x), stratify=y_binary, seed=seed)

    rows = []
    for group_name, cols in feature_groups.items():
        x_tr = x.iloc[train_idx][cols]
        x_te = x.iloc[test_idx][cols]
        y_tr, y_te = y_binary[train_idx], y_binary[test_idx]

        for model_name in model_names:
            model = make_classifier(model_name, seed=seed)
            model.fit(x_tr, y_tr)
            prob = model.predict_proba(x_te)[:, 1]
            record = {
                "feature_set": group_name,
                "n_features": len(cols),
                "model": model_name,
            }
            record.update(classification_metrics(y_te, prob))
            rows.append(record)
    return pd.DataFrame(rows)


def out_of_fold_predictions(
    x: pd.DataFrame,
    y: np.ndarray,
    stratify_on: np.ndarray,
    model_name: str,
    cols: List[str],
    n_splits: int = config.CV_FOLDS,
    seed: int = config.RANDOM_SEED,
) -> np.ndarray:
    """Honest prediction for *every* material, via stratified K-fold.

    Each material is predicted by a model that never saw its label. Needed
    because the single held-out test set contains only a handful of true
    screening candidates -- far too few to estimate screening precision and
    recall. Out-of-fold prediction over the whole space evaluates the surrogate
    against every candidate while keeping the no-leakage guarantee.
    """
    x = x.reset_index(drop=True)
    y = np.asarray(y, dtype=float)
    preds = np.full(len(x), np.nan, dtype=float)

    kf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for train_i, test_i in kf.split(x, stratify_on):
        model = make_regressor(model_name, seed=seed)
        model.fit(x.iloc[train_i][cols], y[train_i])
        preds[test_i] = model.predict(x.iloc[test_i][cols])

    assert not np.isnan(preds).any(), "every row must receive a prediction"
    return preds


def group_permutation_importance(
    model: Pipeline,
    x_test: pd.DataFrame,
    y_test: np.ndarray,
    groups: Dict[str, List[str]],
    n_repeats: int = 5,
    seed: int = config.RANDOM_SEED,
) -> pd.DataFrame:
    """Permute an entire feature *family* at once and measure the damage.

    Why groups rather than single features: with 267 columns, many of them
    strongly correlated (Magpie's mean/range/avdev of the same property, the
    site-resolved differences, the radii that feed both the tolerance factor
    and the octahedral factor), single-feature permutation importance is
    diluted -- the model simply reads the same information from a correlated
    twin and the measured importance collapses towards zero for *every* member
    of a correlated block.

    Permuting a whole family removes that escape route and answers the question
    the ablation is really asking: how much does this family contribute?
    """
    rng = np.random.RandomState(seed)
    baseline = float(mean_absolute_error(y_test, model.predict(x_test)))

    rows = []
    for name, cols in groups.items():
        cols = [c for c in cols if c in x_test.columns]
        if not cols:
            continue
        scores = []
        for _ in range(n_repeats):
            shuffled = x_test.copy()
            perm = rng.permutation(len(shuffled))
            for c in cols:
                shuffled[c] = shuffled[c].values[perm]
            scores.append(float(mean_absolute_error(y_test, model.predict(shuffled))))
        rows.append(
            {
                "group": name,
                "n_features": len(cols),
                "baseline_mae": baseline,
                "permuted_mae_mean": float(np.mean(scores)),
                "importance_mean": float(np.mean(scores)) - baseline,
                "importance_std": float(np.std(scores)),
            }
        )
    return pd.DataFrame(rows).sort_values("importance_mean", ascending=False).reset_index(drop=True)


def permutation_importance_df(
    model: Pipeline,
    x_test: pd.DataFrame,
    y_test: np.ndarray,
    n_repeats: int = 5,
    seed: int = config.RANDOM_SEED,
    scoring: str = "neg_mean_absolute_error",
) -> pd.DataFrame:
    """Permutation importance on the held-out set.

    Preferred over impurity-based importances, which are biased toward
    high-cardinality continuous features and are computed on training data.
    """
    from sklearn.inspection import permutation_importance

    result = permutation_importance(
        model, x_test, y_test, n_repeats=n_repeats, random_state=seed,
        scoring=scoring, n_jobs=-1,
    )
    return (
        pd.DataFrame(
            {
                "feature": list(x_test.columns),
                "importance_mean": result.importances_mean,
                "importance_std": result.importances_std,
            }
        )
        .sort_values("importance_mean", ascending=False)
        .reset_index(drop=True)
    )
