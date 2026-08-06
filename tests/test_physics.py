"""Tests of the crystal-chemistry and electrochemistry maths.

These check the formulae against independently known values -- textbook
tolerance factors, published Shannon radii, the IUPAC NHE offset -- rather than
against whatever the code happens to return.
"""
import math

import pytest

from perovskite_ml import config
from perovskite_ml import data as dataio
from perovskite_ml import features as feat


# --------------------------------------------------------------------------
# Goldschmidt tolerance factor
# --------------------------------------------------------------------------
def test_goldschmidt_matches_hand_calculation():
    """SrTiO3 from published Shannon radii: Sr2+(XII)=1.44, Ti4+(VI)=0.605, O2-=1.40."""
    t = feat.goldschmidt_tolerance_factor(1.44, 0.605, 1.40)
    expected = (1.44 + 1.40) / (math.sqrt(2) * (0.605 + 1.40))
    assert t == pytest.approx(expected)
    # SrTiO3 is the textbook ideal cubic perovskite: t ~ 1.00
    assert t == pytest.approx(1.0016, abs=2e-3)


def test_goldschmidt_ordering_is_chemically_correct():
    """Larger A cation -> larger t. Ba2+ > Sr2+ > Ca2+ gives t decreasing."""
    ba = feat.physical_features_for("Ba", "Ti", {"O": 1.0})["goldschmidt_t"]
    sr = feat.physical_features_for("Sr", "Ti", {"O": 1.0})["goldschmidt_t"]
    ca = feat.physical_features_for("Ca", "Ti", {"O": 1.0})["goldschmidt_t"]
    assert ba > sr > ca
    # BaTiO3 exceeds 1 (it is tetragonally distorted); CaTiO3 falls below
    # (it is orthorhombic). Both are experimentally established.
    assert ba > 1.0
    assert ca < 1.0


def test_goldschmidt_degenerate_input_is_nan_not_exception():
    assert math.isnan(feat.goldschmidt_tolerance_factor(1.0, -1.0, 0.0))


def test_octahedral_factor():
    assert feat.octahedral_factor(0.605, 1.40) == pytest.approx(0.4321, abs=1e-4)
    assert math.isnan(feat.octahedral_factor(0.6, 0.0))


# --------------------------------------------------------------------------
# Bartel tau
# --------------------------------------------------------------------------
def test_bartel_tau_matches_definition():
    r_a, r_b, r_x, n_a = 1.44, 0.605, 1.40, 2
    tau = feat.bartel_tau(r_a, r_b, r_x, n_a)
    ratio = r_a / r_b
    expected = (r_x / r_b) - n_a * (n_a - ratio / math.log(ratio))
    assert tau == pytest.approx(expected)


def test_bartel_tau_classifies_known_perovskites():
    """tau < 4.18 is the published perovskite-formation criterion."""
    for a, b in [("Sr", "Ti"), ("Ba", "Ti"), ("Ca", "Ti"), ("Na", "Ta")]:
        tau = feat.physical_features_for(a, b, {"O": 1.0})["tau_bartel"]
        assert tau < config.TAU_PEROVSKITE_MAX, "{}{}O3 should be perovskite".format(a, b)


def test_bartel_tau_guards_log_singularity():
    """r_A == r_B makes ln(1) = 0; must return NaN, not raise ZeroDivisionError."""
    assert math.isnan(feat.bartel_tau(1.0, 1.0, 1.4, 2))


# --------------------------------------------------------------------------
# Oxidation states
# --------------------------------------------------------------------------
@pytest.mark.parametrize(
    "a,b,anion_charge,expected",
    [
        ("Sr", "Ti", -6, (2, 4)),   # SrTiO3
        ("Na", "Ta", -6, (1, 5)),   # NaTaO3
        ("La", "Al", -6, (3, 3)),   # LaAlO3
        ("Ba", "Ta", -7, (2, 5)),   # BaTaO2N
    ],
)
def test_oxidation_states_charge_balance(a, b, anion_charge, expected):
    ox_a, ox_b, ok = feat.assign_oxidation_states(a, b, anion_charge)
    assert ok is True
    assert ox_a + ox_b == -anion_charge
    assert (ox_a, ox_b) == expected


def test_oxidation_state_assignment_never_raises():
    """Every element pair in the dataset must produce *some* assignment."""
    for a, b in [("Cs", "B"), ("Hg", "Os"), ("Au", "Ag"), ("Be", "W")]:
        ox_a, ox_b, ok = feat.assign_oxidation_states(a, b, -6)
        assert isinstance(ox_a, int) and isinstance(ox_b, int)
        if ok:
            assert ox_a + ox_b == 6


# --------------------------------------------------------------------------
# Electronegativity / Butler-Ginley
# --------------------------------------------------------------------------
def test_mulliken_electronegativity_is_mean_of_ie_and_ea():
    from pymatgen.core import Element

    el = Element("Ti")
    expected = 0.5 * (float(el.ionization_energy) + float(el.electron_affinity))
    assert feat.mulliken_electronegativity("Ti") == pytest.approx(expected)


def test_mulliken_ordering_fluorine_most_electronegative():
    chis = {s: feat.mulliken_electronegativity(s) for s in ["F", "O", "N", "S", "Na", "Cs"]}
    assert chis["F"] > chis["O"] > chis["N"]
    assert chis["Cs"] < chis["Na"] < chis["S"]


def test_butler_ginley_is_geometric_mean_over_five_atoms():
    d = feat.physical_features_for("Sr", "Ti", {"O": 1.0})
    chi = (
        feat.mulliken_electronegativity("Sr")
        * feat.mulliken_electronegativity("Ti")
        * feat.mulliken_electronegativity("O") ** 3
    ) ** (1.0 / 5.0)
    assert d["chi_geometric_mean"] == pytest.approx(chi)
    assert d["butler_ginley_midgap_nhe"] == pytest.approx(chi - config.NHE_ABSOLUTE_EV)


def test_mixed_anion_radius_is_composition_weighted():
    d = feat.physical_features_for("Ba", "Ta", {"O": 2.0 / 3.0, "N": 1.0 / 3.0})
    expected = (2.0 / 3.0) * config.ANION_RADII["O"] + (1.0 / 3.0) * config.ANION_RADII["N"]
    assert d["r_X"] == pytest.approx(expected)


# --------------------------------------------------------------------------
# Formula parsing / site assignment
# --------------------------------------------------------------------------
@pytest.mark.parametrize(
    "formula,a,b,fracs",
    [
        ("SrTiO3", "Sr", "Ti", {"O": 1.0}),
        ("BaTaO2N", "Ba", "Ta", {"O": 2.0 / 3.0, "N": 1.0 / 3.0}),
        ("YLiOFN", "Y", "Li", {"O": 1.0 / 3.0, "F": 1.0 / 3.0, "N": 1.0 / 3.0}),
        ("AlAgN3", "Al", "Ag", {"N": 1.0}),
    ],
)
def test_parse_formula(formula, a, b, fracs):
    got_a, got_b, got_fracs = dataio.parse_formula(formula)
    assert (got_a, got_b) == (a, b)
    assert set(got_fracs) == set(fracs)
    for k, v in fracs.items():
        assert got_fracs[k] == pytest.approx(v)


def test_parse_formula_distinguishes_swapped_pairs():
    """The whole point: AgAlN3 and AlAgN3 must NOT collapse to the same sites."""
    assert dataio.parse_formula("AgAlN3")[:2] == ("Ag", "Al")
    assert dataio.parse_formula("AlAgN3")[:2] == ("Al", "Ag")


def test_parse_formula_rejects_non_abx3():
    with pytest.raises(ValueError):
        dataio.parse_formula("O3")


def test_swapped_pairs_get_different_physical_features():
    """A/B swap must change the descriptors, or the model cannot tell them apart."""
    f1 = feat.physical_features_for("Ca", "Hf", {"O": 1.0})
    f2 = feat.physical_features_for("Hf", "Ca", {"O": 1.0})
    assert f1["goldschmidt_t"] != pytest.approx(f2["goldschmidt_t"])
    assert f1["r_A"] != pytest.approx(f2["r_A"])
