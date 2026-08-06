"""Tests of the water-splitting screening criteria, especially at the boundaries.

Off-by-one or sign errors in these comparisons would silently produce a
plausible-looking but physically wrong shortlist, so each criterion is probed
exactly at its threshold and just either side of it.
"""
import numpy as np
import pandas as pd
import pytest

from perovskite_ml import config
from perovskite_ml import screening as scr


def make_row(gap, cbm_nhe, vbm_nhe, e_form=0.0, formula="XYZ3"):
    return pd.DataFrame(
        {
            "formula": [formula],
            "gap gllbsc": [gap],
            "cbm_nhe": [cbm_nhe],
            "vbm_nhe": [vbm_nhe],
            "e_form": [e_form],
        }
    )


# --------------------------------------------------------------------------
# Gap window boundaries
# --------------------------------------------------------------------------
@pytest.mark.parametrize(
    "gap,expected",
    [
        (config.GAP_MIN_EV - 0.01, False),
        (config.GAP_MIN_EV, True),           # inclusive lower bound
        (2.0, True),
        (config.GAP_MAX_EV, True),           # inclusive upper bound
        (config.GAP_MAX_EV + 0.01, False),
    ],
)
def test_gap_window_boundaries(gap, expected):
    row = make_row(gap, -0.5, 1.8)
    assert bool(scr.apply_criteria(row)["gap_in_window"].iloc[0]) is expected


# --------------------------------------------------------------------------
# Band-edge straddling boundaries
# --------------------------------------------------------------------------
@pytest.mark.parametrize(
    "cbm,expected",
    [(-0.01, True), (0.0, True), (0.01, False)],
)
def test_cbm_must_be_at_or_above_hydrogen_level(cbm, expected):
    """CBM must be <= 0 V vs NHE (more negative = higher in energy)."""
    row = make_row(2.0, cbm, 2.5)
    assert bool(scr.apply_criteria(row)["cbm_reduces_h2"].iloc[0]) is expected


@pytest.mark.parametrize(
    "vbm,expected",
    [(config.E_O2 - 0.01, False), (config.E_O2, True), (config.E_O2 + 0.01, True)],
)
def test_vbm_must_be_at_or_below_oxygen_level(vbm, expected):
    row = make_row(2.0, -0.5, vbm)
    assert bool(scr.apply_criteria(row)["vbm_oxidises_h2o"].iloc[0]) is expected


def test_straddling_sign_convention_is_not_inverted():
    """A material with the edges the wrong way round must be rejected.

    This is the error that would be easiest to make and hardest to spot: on the
    NHE axis more positive means more oxidising, so a *reducing* CBM is a
    negative number. Swapping the inequalities would still yield a shortlist.
    """
    good = make_row(2.0, -0.4, 1.6)
    inverted = make_row(2.0, 1.6, -0.4)
    assert bool(scr.apply_criteria(good)["straddles"].iloc[0]) is True
    assert bool(scr.apply_criteria(inverted)["straddles"].iloc[0]) is False


def test_overpotential_margin_tightens_the_criteria():
    """A marginal straddler passes at margin=0 but fails with headroom demanded."""
    row = make_row(2.0, -0.05, 1.30)
    assert bool(scr.apply_criteria(row, margin=0.0)["straddles"].iloc[0]) is True
    assert bool(scr.apply_criteria(row, margin=0.2)["straddles"].iloc[0]) is False


def test_wide_gap_straddler_fails_only_on_gap():
    """SrTiO3-like: straddles perfectly but absorbs only UV."""
    row = make_row(4.1, -1.54, 2.54)
    crit = scr.apply_criteria(row)
    assert bool(crit["straddles"].iloc[0]) is True
    assert bool(crit["gap_in_window"].iloc[0]) is False
    assert bool(crit["passes_all"].iloc[0]) is False


# --------------------------------------------------------------------------
# Stability filter
# --------------------------------------------------------------------------
@pytest.mark.parametrize(
    "e_form,expected",
    [(-0.5, True), (0.0, True), (config.E_FORM_MAX_EV_PER_ATOM, True),
     (config.E_FORM_MAX_EV_PER_ATOM + 0.01, False)],
)
def test_stability_filter_boundary(e_form, expected):
    row = make_row(2.0, -0.5, 1.8, e_form=e_form)
    assert bool(scr.apply_criteria(row)["stable"].iloc[0]) is expected


def test_stability_filter_can_be_disabled():
    row = make_row(2.0, -0.5, 1.8, e_form=99.0)
    assert bool(scr.apply_criteria(row, e_form_max=None)["passes_all"].iloc[0]) is True


# --------------------------------------------------------------------------
# Physical consistency
# --------------------------------------------------------------------------
def test_straddling_requires_the_gap_to_exceed_1_23_eV():
    """No material with a gap below the thermodynamic minimum may straddle.

    Since VBM = CBM + gap, straddling needs CBM <= 0 and CBM + gap >= 1.23,
    which is only satisfiable when gap >= 1.23 eV.
    """
    for gap in [0.5, 1.0, 1.22]:
        for cbm in np.linspace(-2.0, 0.0, 9):
            row = make_row(gap, cbm, cbm + gap)
            assert bool(scr.apply_criteria(row)["straddles"].iloc[0]) is False


def test_both_band_edge_criteria_genuinely_bind():
    """Neither edge condition is redundant -- each rejects cases the other passes.

    Worth asserting explicitly because it is tempting to assume that a large
    enough gap guarantees the VBM condition once the CBM condition holds. It
    does not: making the CBM *more* reducing pushes the VBM up towards the
    oxygen level at fixed gap, so an over-reducing material fails on the VBM.
    """
    # Passes CBM, fails VBM: very reducing edges, VBM lands above 1.23 V.
    only_cbm = make_row(1.5, -1.0, 0.5)
    crit = scr.apply_criteria(only_cbm)
    assert bool(crit["cbm_reduces_h2"].iloc[0]) is True
    assert bool(crit["vbm_oxidises_h2o"].iloc[0]) is False

    # Passes VBM, fails CBM: very oxidising edges, CBM sits below H+/H2.
    only_vbm = make_row(1.5, 0.5, 2.0)
    crit = scr.apply_criteria(only_vbm)
    assert bool(crit["cbm_reduces_h2"].iloc[0]) is False
    assert bool(crit["vbm_oxidises_h2o"].iloc[0]) is True


def test_nhe_conversion_matches_iupac_constant():
    from perovskite_ml import data as dataio

    df = pd.DataFrame(
        {
            "vbm": [6.98], "cbm": [2.90], "gap gllbsc": [4.08],
            "e_form": [-0.24], "formula": ["SrTiO3"],
        }
    )
    out = dataio.add_derived_columns(df)
    assert out["vbm_nhe"].iloc[0] == pytest.approx(6.98 - config.NHE_ABSOLUTE_EV)
    assert out["cbm_nhe"].iloc[0] == pytest.approx(2.90 - config.NHE_ABSOLUTE_EV)
    assert config.NHE_ABSOLUTE_EV == pytest.approx(4.44)


# --------------------------------------------------------------------------
# Ranking
# --------------------------------------------------------------------------
def test_ranking_uses_bottleneck_headroom():
    """A balanced candidate must outrank one with a large but lopsided margin."""
    df = pd.DataFrame(
        {
            "formula": ["Balanced", "Lopsided"],
            "gap gllbsc": [2.0, 2.6],
            "cbm_nhe": [-0.40, -0.02],
            "vbm_nhe": [1.60, 2.58],
            "e_form": [0.0, 0.0],
        }
    )
    ranked = scr.rank_candidates(df)
    assert list(ranked["formula"]) == ["Balanced", "Lopsided"]
    assert ranked["min_headroom_v"].iloc[0] == pytest.approx(0.37, abs=1e-6)


def test_funnel_is_monotonically_non_increasing():
    df = pd.DataFrame(
        {
            "formula": ["A", "B", "C"],
            "gap gllbsc": [0.0, 2.0, 4.0],
            "cbm_nhe": [0.0, -0.5, -1.5],
            "vbm_nhe": [0.0, 1.5, 2.5],
            "e_form": [0.0, 0.0, 0.0],
        }
    )
    counts = list(scr.screening_funnel(df)["n_remaining"])
    assert counts == sorted(counts, reverse=True)


# --------------------------------------------------------------------------
# Surrogate screening bookkeeping
# --------------------------------------------------------------------------
def test_surrogate_screening_perfect_prediction_gives_perfect_scores():
    df = pd.DataFrame(
        {
            "formula": ["A", "B", "C", "D"],
            "gap gllbsc": [2.0, 4.0, 0.0, 2.5],
            "cbm_nhe": [-0.5, -1.5, 0.0, -0.3],
            "vbm_nhe": [1.5, 2.5, 0.0, 2.2],
            "e_form": [0.0, 0.0, 0.0, 0.0],
        }
    )
    idx = np.arange(len(df))
    perf = scr.surrogate_screening_performance(df, df["gap gllbsc"].values, idx)
    assert perf["precision"] == pytest.approx(1.0)
    assert perf["recall"] == pytest.approx(1.0)
    assert perf["false_positives"] == 0 and perf["false_negatives"] == 0
