"""Active-learning experiment.

Question
--------
A self-driving lab (or a DFT queue) can only afford to label a small fraction of
candidate space. Does choosing *what to label next* by model uncertainty beat
choosing at random?

Protocol
--------
* Fixed held-out test set, never acquirable.
* Start from a small randomly-labelled seed pool, identical across strategies
  for a given repeat seed, so the curves start from the same point.
* Each round: fit, score the unlabelled pool, acquire a batch, refit, evaluate.
* Repeat over several seeds and report mean +/- standard deviation. A single
  active-learning run is nearly meaningless -- the variance between seeds is
  usually larger than the gap between strategies.

Two outcome measures, because they answer different questions:

1. **Test RMSE** -- is the surrogate becoming a better model?
2. **Discovery count** -- how many members of the *discovery target* set has the
   campaign actually labelled? This is what a lab cares about, and it is a
   different objective from global model accuracy.

Choice of discovery target (stated explicitly, because it matters)
------------------------------------------------------------------
The target passed to these functions is "has a gap inside the 1.5-3.0 eV solar
window" (n = 216 of 18,928, a 1.1% base rate), **not** the final 11-material
water-splitting shortlist. The reason is statistical honesty rather than
convenience: the full four-criterion shortlist has a 0.06% base rate, so a
tractable pool contains only two or three such materials and the resulting
"discovery curve" would be dominated by which seed happened to draw one. We
report the metric that can actually distinguish the strategies, and say so.

The gap is also the physically right quantity for this loop: it is the
expensive DFT observable being emulated, whereas the band edges follow cheaply
from it once the composition is known (Butler-Ginley).

Choice of surrogate
-------------------
The surrogate is a random forest rather than a Gaussian process. Liang et al.
benchmarked Bayesian optimisation across five experimental materials-science
domains and found random forests competitive with anisotropic-kernel GPs, both
beating the commonly used isotropic-kernel GP -- and a forest carries no
distributional assumptions, costs less per refit, and needs less initial
hyperparameter tuning, which matters when the loop refits it many times.

Reference: Q. Liang, A. E. Gongora, Z. Ren, A. Tiihonen, Z. Liu, S. Sun et al.,
npj Comput. Mater. 7 (2021) 188.

Strategies
----------
``random``       uniform sampling (the honest baseline)
``uncertainty``  maximum random-forest ensemble disagreement (pure exploration)
``greedy``       highest predicted gap-suitability (pure exploitation)
``ucb``          predicted suitability + kappa * uncertainty (a balance)

Reporting commitment: if uncertainty sampling does not beat random here, the
result is reported as such. A negative result honestly reported is worth more
than a fabricated win.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from . import config
from .uncertainty import forest_prediction_with_std

STRATEGIES = ("random", "uncertainty", "greedy", "ucb")


def _make_al_forest(seed: int, n_estimators: int = 100) -> Pipeline:
    """A deliberately smaller forest: the AL loop refits it many times.

    Forest rather than GP, after Liang et al., npj Comput. Mater. 7 (2021) 188.
    """
    return Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            (
                "model",
                RandomForestRegressor(
                    n_estimators=n_estimators,
                    min_samples_leaf=1,
                    n_jobs=-1,
                    random_state=seed,
                ),
            ),
        ]
    )


def suitability_score(gap: np.ndarray) -> np.ndarray:
    """How close a gap is to the middle of the water-splitting window.

    Maps the gap onto [0, 1], peaking at the centre of [GAP_MIN, GAP_MAX] and
    decaying outside it. Used by the exploitation-flavoured strategies so that
    "good" means "useful for water splitting", not "large gap".
    """
    centre = 0.5 * (config.GAP_MIN_EV + config.GAP_MAX_EV)
    half_width = 0.5 * (config.GAP_MAX_EV - config.GAP_MIN_EV)
    return np.exp(-0.5 * ((np.asarray(gap, dtype=float) - centre) / half_width) ** 2)


def _select_batch(
    strategy: str,
    pool_idx: np.ndarray,
    model: Optional[Pipeline],
    x_pool: pd.DataFrame,
    batch_size: int,
    rng: np.random.RandomState,
    kappa: float = 1.0,
) -> np.ndarray:
    """Choose which pool members to label next."""
    batch_size = min(batch_size, len(pool_idx))
    if batch_size <= 0:
        return np.array([], dtype=int)

    if strategy == "random" or model is None:
        return rng.choice(pool_idx, size=batch_size, replace=False)

    mean, std = forest_prediction_with_std(model, x_pool)

    if strategy == "uncertainty":
        score = std
    elif strategy == "greedy":
        score = suitability_score(mean)
    elif strategy == "ucb":
        # Scale-free combination: both terms normalised to unit spread so kappa
        # is interpretable and neither term silently dominates.
        s_norm = std / (std.std() + 1e-12)
        m_norm = suitability_score(mean)
        m_norm = m_norm / (m_norm.std() + 1e-12)
        score = m_norm + kappa * s_norm
    else:
        raise ValueError("Unknown strategy: {}".format(strategy))

    top = np.argsort(score)[::-1][:batch_size]
    return pool_idx[top]


def run_campaign(
    x: pd.DataFrame,
    y: np.ndarray,
    is_target: np.ndarray,
    strategy: str,
    seed: int,
    seed_size: int = config.AL_SEED_SIZE,
    batch_size: int = config.AL_BATCH_SIZE,
    n_rounds: int = config.AL_ROUNDS,
    test_idx: Optional[np.ndarray] = None,
    pool_idx: Optional[np.ndarray] = None,
) -> pd.DataFrame:
    """Run one active-learning campaign and return its learning curve."""
    rng = np.random.RandomState(seed)

    x = x.reset_index(drop=True)
    y = np.asarray(y, dtype=float)
    is_target = np.asarray(is_target, dtype=bool)

    if test_idx is None or pool_idx is None:
        raise ValueError("test_idx and pool_idx must be supplied explicitly")

    x_test = x.iloc[test_idx]
    y_test = y[test_idx]

    # Identical seed set across strategies for this repeat seed.
    labelled = list(rng.choice(pool_idx, size=seed_size, replace=False))
    unlabelled = np.array([i for i in pool_idx if i not in set(labelled)], dtype=int)

    rows = []
    for round_i in range(n_rounds + 1):
        model = _make_al_forest(seed)
        model.fit(x.iloc[labelled], y[labelled])
        pred = model.predict(x_test)
        rmse = float(np.sqrt(np.mean((y_test - pred) ** 2)))
        mae = float(np.mean(np.abs(y_test - pred)))

        lab = np.array(labelled, dtype=int)
        rows.append(
            {
                "strategy": strategy,
                "seed": seed,
                "round": round_i,
                "n_labelled": len(labelled),
                "test_rmse": rmse,
                "test_mae": mae,
                "targets_found": int(is_target[lab].sum()),
                "gapped_found": int((y[lab] > 0).sum()),
            }
        )

        if round_i == n_rounds or len(unlabelled) == 0:
            break

        chosen = _select_batch(
            strategy, unlabelled, model, x.iloc[unlabelled], batch_size, rng
        )
        labelled.extend(chosen.tolist())
        chosen_set = set(chosen.tolist())
        unlabelled = np.array([i for i in unlabelled if i not in chosen_set], dtype=int)

    return pd.DataFrame(rows)


def run_experiment(
    x: pd.DataFrame,
    y: np.ndarray,
    is_target: np.ndarray,
    strategies: Sequence[str] = STRATEGIES,
    n_seeds: int = config.AL_N_SEEDS,
    pool_size: int = config.AL_POOL_SIZE,
    seed_size: int = config.AL_SEED_SIZE,
    batch_size: int = config.AL_BATCH_SIZE,
    n_rounds: int = config.AL_ROUNDS,
    base_seed: int = config.RANDOM_SEED,
) -> pd.DataFrame:
    """Full experiment: every strategy x every repeat seed.

    The pool is subsampled to ``pool_size`` for tractability, but stratified on
    the discovery target so the rare positives keep their proportion -- an
    unstratified subsample of a 1% class has enough sampling noise to swamp the
    difference between acquisition strategies.
    """
    from sklearn.model_selection import train_test_split

    x = x.reset_index(drop=True)
    y = np.asarray(y, dtype=float)
    is_target = np.asarray(is_target, dtype=bool)

    # Stratify on a 3-level label so both gapped materials and true candidates
    # keep their proportions in the subsample and in the test split.
    strata = np.zeros(len(x), dtype=int)
    strata[y > 0] = 1
    strata[is_target] = 2

    n = len(x)
    if pool_size < n:
        keep, _ = train_test_split(
            np.arange(n), train_size=pool_size, random_state=base_seed, stratify=strata
        )
    else:
        keep = np.arange(n)

    test_idx, pool_idx = train_test_split(
        keep, train_size=0.25, random_state=base_seed, stratify=strata[keep]
    )

    frames: List[pd.DataFrame] = []
    for strategy in strategies:
        for k in range(n_seeds):
            frames.append(
                run_campaign(
                    x,
                    y,
                    is_target,
                    strategy=strategy,
                    seed=base_seed + k,
                    seed_size=seed_size,
                    batch_size=batch_size,
                    n_rounds=n_rounds,
                    test_idx=test_idx,
                    pool_idx=pool_idx,
                )
            )
    return pd.concat(frames, ignore_index=True)


def summarise_experiment(curves: pd.DataFrame) -> pd.DataFrame:
    """Mean and standard deviation across seeds, per strategy per round."""
    grouped = curves.groupby(["strategy", "round"], as_index=False).agg(
        n_labelled=("n_labelled", "mean"),
        rmse_mean=("test_rmse", "mean"),
        rmse_std=("test_rmse", "std"),
        targets_mean=("targets_found", "mean"),
        targets_std=("targets_found", "std"),
        gapped_mean=("gapped_found", "mean"),
        gapped_std=("gapped_found", "std"),
    )
    return grouped


def compare_final(curves: pd.DataFrame) -> pd.DataFrame:
    """Paired comparison at the final round, against the random baseline.

    Because every strategy shares seed ``s``'s initial pool, the comparison can
    be made *paired* per seed, which is far more sensitive than comparing
    unpaired means.
    """
    final_round = curves["round"].max()
    final = curves[curves["round"] == final_round]

    pivot_rmse = final.pivot(index="seed", columns="strategy", values="test_rmse")
    pivot_found = final.pivot(index="seed", columns="strategy", values="targets_found")

    rows = []
    for strategy in pivot_rmse.columns:
        d_rmse = pivot_rmse[strategy] - pivot_rmse.get("random")
        d_found = pivot_found[strategy] - pivot_found.get("random")
        rows.append(
            {
                "strategy": strategy,
                "final_rmse_mean": float(pivot_rmse[strategy].mean()),
                "final_rmse_std": float(pivot_rmse[strategy].std()),
                "rmse_delta_vs_random_mean": float(d_rmse.mean()),
                "rmse_delta_vs_random_std": float(d_rmse.std()),
                "rmse_wins_vs_random": int((d_rmse < 0).sum()),
                "final_targets_mean": float(pivot_found[strategy].mean()),
                "final_targets_std": float(pivot_found[strategy].std()),
                "targets_delta_vs_random_mean": float(d_found.mean()),
                "targets_wins_vs_random": int((d_found > 0).sum()),
                "n_seeds": int(len(pivot_rmse)),
            }
        )
    return pd.DataFrame(rows)
