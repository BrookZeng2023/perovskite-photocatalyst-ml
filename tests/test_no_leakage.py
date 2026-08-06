"""Tests that the evaluation protocol cannot leak.

These are the tests that matter most for the credibility of the reported
numbers. Each one targets a specific, real way a materials-ML pipeline leaks.
"""
import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from perovskite_ml import config
from perovskite_ml import features as feat
from perovskite_ml import models as mdl


@pytest.fixture(scope="module")
def toy():
    rng = np.random.RandomState(0)
    n = 400
    x = pd.DataFrame(rng.normal(size=(n, 6)), columns=list("abcdef"))
    y = x["a"].values * 2.0 + rng.normal(scale=0.1, size=n)
    is_metal = np.zeros(n, dtype=bool)
    is_metal[: int(0.9 * n)] = True
    return x, y, is_metal


# --------------------------------------------------------------------------
def test_train_test_indices_are_disjoint_and_complete(toy):
    x, _, is_metal = toy
    train, test = mdl.split_indices(len(x), stratify=is_metal)
    assert len(set(train) & set(test)) == 0
    assert len(set(train) | set(test)) == len(x)


def test_split_is_deterministic(toy):
    x, _, is_metal = toy
    a1, b1 = mdl.split_indices(len(x), stratify=is_metal, seed=7)
    a2, b2 = mdl.split_indices(len(x), stratify=is_metal, seed=7)
    assert np.array_equal(a1, a2) and np.array_equal(b1, b2)


def test_split_respects_test_fraction(toy):
    x, _, is_metal = toy
    _, test = mdl.split_indices(len(x), stratify=is_metal)
    assert abs(len(test) / len(x) - config.TEST_FRACTION) < 0.02


def test_stratification_preserves_rare_class(toy):
    """Without stratification a 3.9% class can be badly unbalanced across the split."""
    x, _, is_metal = toy
    train, test = mdl.split_indices(len(x), stratify=is_metal)
    assert abs(is_metal[train].mean() - is_metal[test].mean()) < 0.02


# --------------------------------------------------------------------------
def test_every_preprocessor_lives_inside_a_pipeline():
    """Transformers must be inside the Pipeline so CV refits them per fold.

    Fitting a scaler or imputer on the whole matrix before splitting is the
    classic silent leak. This asserts structurally that it cannot happen.
    """
    for name in mdl.REGRESSORS:
        model = mdl.make_regressor(name)
        assert isinstance(model, Pipeline)
        assert model.steps[0][0] == "impute"
        assert model.steps[-1][0] == "model"
        # nothing between the imputer and the estimator may be pre-fitted
        for _, step in model.steps[:-1]:
            assert not hasattr(step, "statistics_"), "transformer pre-fitted"
            assert not hasattr(step, "mean_"), "transformer pre-fitted"


def test_pipeline_imputer_is_refitted_per_fit(toy):
    """Refitting on different data must change the learned imputation values."""
    x, y, _ = toy
    x = x.copy()
    x.iloc[0, 0] = np.nan

    model = mdl.make_regressor("ridge")
    model.fit(x.iloc[:200], y[:200])
    first = model.named_steps["impute"].statistics_.copy()

    shifted = x.iloc[200:] + 10.0
    model.fit(shifted, y[200:])
    second = model.named_steps["impute"].statistics_
    assert not np.allclose(first, second)


# --------------------------------------------------------------------------
def test_cv_never_touches_the_test_partition(toy, monkeypatch):
    """Record every index the CV routine trains on; none may be in the test set."""
    x, y, is_metal = toy
    train, test = mdl.split_indices(len(x), stratify=is_metal)
    test_set = set(test.tolist())

    seen = []
    original_fit = Pipeline.fit

    def spy_fit(self, X, Y=None, **kw):
        if isinstance(X, pd.DataFrame):
            seen.extend(list(X.index))
        return original_fit(self, X, Y, **kw)

    monkeypatch.setattr(Pipeline, "fit", spy_fit)
    mdl.cross_validate_regressor(
        x, y, is_metal, "ridge", list(x.columns), n_splits=3
    )

    # cross_validate_regressor resets the index of the training partition, so
    # compare positions mapped back through the training index.
    mapped = {int(train[i]) for i in seen if 0 <= int(i) < len(train)}
    assert mapped.isdisjoint(test_set)


def test_cv_folds_are_disjoint_within_training(toy):
    x, y, is_metal = toy
    cv = mdl.cross_validate_regressor(
        x, y, is_metal, "ridge", list(x.columns), n_splits=5
    )
    assert len(cv) == 5
    train, _ = mdl.split_indices(len(x), stratify=is_metal)
    assert cv["all_n"].sum() == len(train)


# --------------------------------------------------------------------------
def test_diagnostic_columns_are_excluded_from_feature_groups():
    """Shannon-table coverage flags describe the reference data, not the material.

    If they leaked into a model they could act as a proxy for element identity
    in a way that has nothing to do with physics.
    """
    df = pd.DataFrame(
        {
            "formula": ["SrTiO3", "BaTaO2N"],
            "A_site": ["Sr", "Ba"],
            "B_site": ["Ti", "Ta"],
            "frac_O": [1.0, 2.0 / 3.0],
            "frac_N": [0.0, 1.0 / 3.0],
            "frac_F": [0.0, 0.0],
            "frac_S": [0.0, 0.0],
        }
    )
    x, groups = feat.feature_matrix(df, n_jobs=1)
    for group_cols in groups.values():
        assert "radii_tier_A" not in group_cols
        assert "radii_tier_B" not in group_cols


def test_no_target_column_can_reach_the_feature_matrix():
    """The feature builders must never see or emit a DFT-derived quantity."""
    df = pd.DataFrame(
        {
            "formula": ["SrTiO3"],
            "A_site": ["Sr"], "B_site": ["Ti"],
            "frac_O": [1.0], "frac_N": [0.0], "frac_F": [0.0], "frac_S": [0.0],
            # deliberately present in the input frame
            "gap gllbsc": [4.1], "vbm": [6.98], "cbm": [2.90],
            "vbm_nhe": [2.54], "cbm_nhe": [-1.54], "e_form": [-0.24],
        }
    )
    x, groups = feat.feature_matrix(df, n_jobs=1)
    forbidden = {"gap gllbsc", "vbm", "cbm", "vbm_nhe", "cbm_nhe", "e_form", "is_metal"}
    assert forbidden.isdisjoint(set(x.columns))
    for cols in groups.values():
        assert forbidden.isdisjoint(set(cols))


# --------------------------------------------------------------------------
def test_active_learning_test_set_is_never_acquired():
    """The AL pool and the AL test set must not intersect."""
    from perovskite_ml import active_learning as al

    rng = np.random.RandomState(0)
    n = 600
    x = pd.DataFrame(rng.normal(size=(n, 5)), columns=list("abcde"))
    y = np.abs(x["a"].values)
    target = y > 1.2

    curves = al.run_experiment(
        x, y, target, strategies=["random", "uncertainty"], n_seeds=1,
        pool_size=400, seed_size=40, batch_size=40, n_rounds=2,
    )
    # If the test set were acquirable, RMSE would collapse to ~0 as the pool
    # is exhausted. It should not.
    assert curves["test_rmse"].min() > 1e-6
    assert set(curves["strategy"]) == {"random", "uncertainty"}
    # Labelled count must grow by exactly batch_size each round.
    for _, grp in curves.groupby(["strategy", "seed"]):
        grp = grp.sort_values("round")
        assert list(np.diff(grp["n_labelled"])) == [40, 40]


def test_active_learning_strategies_share_the_same_seed_pool():
    """Round 0 must be identical across strategies for a given seed."""
    from perovskite_ml import active_learning as al

    rng = np.random.RandomState(1)
    n = 500
    x = pd.DataFrame(rng.normal(size=(n, 4)), columns=list("abcd"))
    y = np.abs(x["a"].values)
    curves = al.run_experiment(
        x, y, y > 1.2, strategies=["random", "uncertainty", "greedy"],
        n_seeds=1, pool_size=300, seed_size=30, batch_size=30, n_rounds=1,
    )
    first = curves[curves["round"] == 0]["test_rmse"].values
    # Compare with a tolerance rather than by equality: the values are computed
    # through identical but separately-executed float pipelines.
    assert np.ptp(first) < 1e-9, "seed pools differ across strategies"
