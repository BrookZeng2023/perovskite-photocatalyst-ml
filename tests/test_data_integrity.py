"""Tests against the real dataset.

These verify the assumptions the whole analysis rests on -- the band-edge sign
convention above all. They are skipped automatically if the dataset has not
been downloaded.
"""
import numpy as np
import pytest

from perovskite_ml import config
from perovskite_ml import data as dataio
from perovskite_ml import screening as scr


def test_dataset_shape_matches_publication(dataset):
    """Castelli et al. (2012) report ~19,000 cubic perovskites."""
    assert len(dataset) == 18928
    assert dataset["formula"].nunique() == 18928


def test_no_missing_values(dataset):
    assert int(dataset.isna().sum().sum()) == 0


def test_published_gap_is_quantised_to_0p1_eV(dataset):
    """`gap gllbsc` is reported on a 0.1 eV grid (66 unique values, one at 3.05).

    Worth pinning down because it bounds the best achievable regression error:
    rounding alone contributes ~0.025 eV of mean absolute error. That is two
    orders of magnitude below the errors our models actually make, so it is not
    a limiting factor -- but a future model claiming MAE well below 0.05 eV on
    this target would be fitting the rounding, not the physics.
    """
    unique = np.unique(dataset["gap gllbsc"].values)
    off_grid = unique[np.abs(unique * 10 - np.round(unique * 10)) > 1e-9]
    assert len(unique) < 100
    assert len(off_grid) <= 1


def test_band_edge_convention_vbm_minus_cbm_equals_gap(dataset):
    """The load-bearing assumption of the entire screening step.

    `vbm` and `cbm` are absolute energies below vacuum, so the gap is
    vbm - cbm (NOT cbm - vbm). If this were inverted, every band-edge
    conclusion in the project would flip sign.

    The band edges carry full precision while the gap column is rounded to
    0.1 eV, so the residual is bounded by half a quantum (0.05 eV) and its
    median is exactly zero. Both are asserted: a genuine convention error would
    produce residuals of order the gap itself, not of order the rounding.
    """
    gapped = dataset[dataset["gap gllbsc"] > 0]
    residual = (gapped["vbm"] - gapped["cbm"]) - gapped["gap gllbsc"]
    assert np.abs(residual).max() <= 0.05 + 1e-9
    assert np.abs(residual).median() < 1e-9

    # The inverted convention must be decisively worse, not marginally so.
    inverted = (gapped["cbm"] - gapped["vbm"]) - gapped["gap gllbsc"]
    assert np.abs(inverted).mean() > 100 * np.abs(residual).mean()


def test_metals_have_coincident_band_edges(dataset):
    metals = dataset[dataset["gap gllbsc"] <= 0]
    assert np.abs(metals["vbm"] - metals["cbm"]).max() < 1e-9


def test_nhe_conversion_is_applied_consistently(dataset):
    assert np.allclose(dataset["vbm_nhe"], dataset["vbm"] - config.NHE_ABSOLUTE_EV)
    assert np.allclose(dataset["cbm_nhe"], dataset["cbm"] - config.NHE_ABSOLUTE_EV)


def test_anion_fractions_sum_to_one(dataset):
    total = sum(dataset["frac_" + a] for a in config.ANIONS)
    assert np.allclose(total, 1.0)


def test_ab_sites_are_never_anions(dataset):
    assert not dataset["A_site"].isin(config.ANION_RADII).any()
    assert not dataset["B_site"].isin(config.ANION_RADII).any()


# --------------------------------------------------------------------------
# Physics sanity: known materials must land where the literature says
# --------------------------------------------------------------------------
@pytest.mark.parametrize(
    "formula,gap_lo,gap_hi",
    [
        ("BaTaO2N", 1.7, 2.3),   # experiment ~1.9 eV
        ("SrTaO2N", 1.8, 2.4),   # experiment ~2.1 eV
        ("LaTiO2N", 2.0, 2.8),   # experiment ~2.1 eV
    ],
)
def test_known_visible_light_oxynitrides_have_visible_gaps(dataset, formula, gap_lo, gap_hi):
    row = dataset[dataset["formula"] == formula]
    assert len(row) == 1, "{} missing from dataset".format(formula)
    assert gap_lo <= float(row["gap gllbsc"].iloc[0]) <= gap_hi


@pytest.mark.parametrize("formula", ["SrTiO3", "NaTaO3", "KTaO3", "BaTiO3", "CaTiO3"])
def test_classic_uv_photocatalysts_straddle_the_redox_window(dataset, formula):
    """These are established water-splitting materials; they must straddle.

    They are excluded from the final shortlist only by the 3.0 eV gap ceiling,
    not by bad band-edge placement -- which is the physically correct outcome
    for UV-only absorbers.
    """
    row = dataset[dataset["formula"] == formula]
    assert len(row) == 1
    crit = scr.apply_criteria(row)
    assert bool(crit["straddles"].iloc[0]) is True


def test_shortlist_recovers_known_photocatalysts(dataset):
    """The screen must rediscover materials already demonstrated experimentally.

    A screen that finds nothing humanity already knows about is not credible.
    """
    shortlist = scr.annotate_known(scr.rank_candidates(dataset))
    assert len(shortlist) > 0
    known = set(shortlist[shortlist["known_photocatalyst"]]["formula"])
    # The oxynitride family is the established visible-light chemistry here.
    assert {"BaTaO2N", "SrTaO2N", "LaTiO2N"}.issubset(known)


def test_every_shortlist_entry_satisfies_every_criterion(dataset):
    shortlist = scr.rank_candidates(dataset)
    assert (shortlist["gap gllbsc"] >= config.GAP_MIN_EV).all()
    assert (shortlist["gap gllbsc"] <= config.GAP_MAX_EV).all()
    assert (shortlist["cbm_nhe"] <= config.E_H2).all()
    assert (shortlist["vbm_nhe"] >= config.E_O2).all()
    assert (shortlist["e_form"] <= config.E_FORM_MAX_EV_PER_ATOM).all()
    assert (shortlist["min_headroom_v"] >= 0).all()


def test_shortlist_is_sorted_by_bottleneck_headroom(dataset):
    shortlist = scr.rank_candidates(dataset)
    assert list(shortlist["min_headroom_v"]) == sorted(
        shortlist["min_headroom_v"], reverse=True
    )


def test_stricter_margin_yields_a_subset(dataset):
    loose = set(scr.rank_candidates(dataset, margin=0.0)["formula"])
    strict = set(scr.rank_candidates(dataset, margin=0.2)["formula"])
    assert strict.issubset(loose)


# --------------------------------------------------------------------------
def test_formula_and_geometry_site_assignment_mostly_agree(dataset):
    """Cross-check the two conventions on a sample; documented rate is 97.3%."""
    try:
        raw = dataio.load_raw()
    except Exception as exc:  # pragma: no cover
        pytest.skip("raw structures unavailable: {}".format(exc))

    sample = raw.sample(500, random_state=0)
    agree = 0
    for formula, struct in zip(sample["formula"], sample["structure"]):
        f_a, f_b, _ = dataio.parse_formula(formula)
        g_a, g_b, _ = dataio.assign_ab_sites(struct)
        agree += int((f_a, f_b) == (g_a, g_b))
    assert agree / len(sample) > 0.93
