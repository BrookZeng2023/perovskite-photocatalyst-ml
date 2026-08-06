"""Water-splitting screening criteria and candidate ranking.

The physics
-----------
For a single-absorber ("one-photon") overall water-splitting photocatalyst the
material must satisfy three independent conditions:

1. **Gap magnitude.** The gap must exceed the 1.23 eV thermodynamic minimum for
   water splitting, with enough margin to cover the kinetic overpotentials of
   both half reactions and carrier thermalisation losses -- in practice
   >= 1.5 eV. It must also stay low enough to absorb a useful share of the
   solar spectrum, <= 3.0 eV.

2. **Band-edge straddling.** Energetics alone are not enough: the conduction
   band minimum must lie *above* (more negative than) the H+/H2 level at 0 V
   vs NHE so that photoexcited electrons can reduce protons, and the valence
   band maximum must lie *below* (more positive than) the O2/H2O level at
   1.23 V vs NHE so that holes can oxidise water. A material can have a
   perfect 2 eV gap and still be useless if the gap sits in the wrong place.

3. **Stability.** A photocatalyst that decomposes in water is not a
   photocatalyst.

Honest caveat on criterion 3
----------------------------
This dataset provides a heat of formation, not an energy above the convex hull.
``e_form`` is therefore a weaker stability filter than a proper hull distance:
it tells us the compound is favourable against its chosen reference states, not
that it is the ground state at that composition. Castelli et al. accounted for
this separately with a Pourbaix-style aqueous stability analysis, which is
outside the scope of this reproduction. Candidates emerging here are
*screening hypotheses*, not predicted-stable materials.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from . import config


# --------------------------------------------------------------------------
# Literature reference set (for validation, not for training)
# --------------------------------------------------------------------------
# Materials independently established in the experimental literature as
# photocatalysts (or photocatalyst hosts) for water splitting. Used only to
# sanity-check that the screen rediscovers known chemistry.
KNOWN_PHOTOCATALYSTS: Dict[str, str] = {
    "SrTiO3": "Archetypal UV water-splitting photocatalyst; Al-doped SrTiO3 reaches near-unity quantum efficiency (Takata et al., Nature 581, 411, 2020)",
    "NaTaO3": "La-doped NaTaO3, among the most active UV overall water-splitting oxides (Kato, Asakura & Kudo, JACS 125, 3082, 2003)",
    "KTaO3": "UV-active tantalate photocatalyst (Kudo & Miseki, Chem. Soc. Rev. 38, 253, 2009)",
    "BaTiO3": "Ferroelectric titanate studied for photocatalytic water splitting",
    "CaTiO3": "Titanate perovskite photocatalyst (UV)",
    "BaTaO2N": "Visible-light oxynitride, ~1.9 eV, overall water splitting with cocatalysts (Higashi et al., JACS 143, 3395, 2021)",
    "SrTaO2N": "Visible-light oxynitride photocatalyst (~2.1 eV)",
    "CaTaO2N": "Visible-light oxynitride photocatalyst (~2.4 eV)",
    "LaTiO2N": "Visible-light oxynitride, H2 and O2 evolution (Kasahara et al., J. Phys. Chem. A 106, 6750, 2002)",
    "LaTaON2": "Narrow-gap oxynitride (~2.0 eV) photocatalyst",
    "AgNbO3": "Visible-light-responsive niobate photocatalyst",
    "BaZrO3": "Wide-gap zirconate, UV water splitting",
    "SrZrO3": "Wide-gap zirconate photocatalyst",
    "LaFeO3": "Visible-light ferrite, H2 evolution",
    "BiFeO3": "Visible-light multiferroic studied for photocatalysis",
}


# --------------------------------------------------------------------------
# Criteria
# --------------------------------------------------------------------------
def apply_criteria(
    df: pd.DataFrame,
    gap_col: str = "gap gllbsc",
    vbm_col: str = "vbm_nhe",
    cbm_col: str = "cbm_nhe",
    margin: float = 0.0,
    e_form_max: Optional[float] = config.E_FORM_MAX_EV_PER_ATOM,
) -> pd.DataFrame:
    """Evaluate each screening criterion separately, then jointly.

    ``margin`` is the overpotential headroom (in V) demanded beyond the bare
    thermodynamic straddle on *each* band edge. margin=0 reproduces the
    textbook straddling condition; margin=0.2 is closer to a working device.

    Returns a frame of boolean columns -- one per criterion plus ``passes_all``
    -- aligned to ``df``'s index, so the funnel can be reported stage by stage.
    """
    gap = df[gap_col]
    out = pd.DataFrame(index=df.index)

    out["gap_above_min"] = gap >= config.GAP_MIN_EV
    out["gap_below_max"] = gap <= config.GAP_MAX_EV
    out["gap_in_window"] = out["gap_above_min"] & out["gap_below_max"]

    # CBM must sit above H+/H2 => more negative than 0 V vs NHE.
    out["cbm_reduces_h2"] = df[cbm_col] <= (config.E_H2 - margin)
    # VBM must sit below O2/H2O => more positive than 1.23 V vs NHE.
    out["vbm_oxidises_h2o"] = df[vbm_col] >= (config.E_O2 + margin)
    out["straddles"] = out["cbm_reduces_h2"] & out["vbm_oxidises_h2o"]

    if e_form_max is not None:
        out["stable"] = df["e_form"] <= e_form_max
    else:
        out["stable"] = True

    out["passes_all"] = out["gap_in_window"] & out["straddles"] & out["stable"]
    return out


def screening_funnel(
    df: pd.DataFrame, margin: float = 0.0, e_form_max: Optional[float] = config.E_FORM_MAX_EV_PER_ATOM
) -> pd.DataFrame:
    """Cumulative funnel: how many survive each criterion, applied in order."""
    crit = apply_criteria(df, margin=margin, e_form_max=e_form_max)

    stages: List[Dict[str, object]] = []
    running = pd.Series(True, index=df.index)

    def step(label: str, mask: pd.Series) -> None:
        nonlocal running
        running = running & mask
        stages.append({"stage": label, "n_remaining": int(running.sum())})

    stages.append({"stage": "all cubic perovskites", "n_remaining": int(len(df))})
    step("non-metallic (gap > 0)", df["gap gllbsc"] > 0)
    step("gap >= {:.1f} eV".format(config.GAP_MIN_EV), crit["gap_above_min"])
    step("gap <= {:.1f} eV".format(config.GAP_MAX_EV), crit["gap_below_max"])
    step("CBM above H+/H2", crit["cbm_reduces_h2"])
    step("VBM below O2/H2O", crit["vbm_oxidises_h2o"])
    if e_form_max is not None:
        step("e_form <= {:.2f} eV/atom".format(e_form_max), crit["stable"])
    return pd.DataFrame(stages)


def rank_candidates(
    df: pd.DataFrame,
    margin: float = 0.0,
    e_form_max: Optional[float] = config.E_FORM_MAX_EV_PER_ATOM,
) -> pd.DataFrame:
    """Return the passing candidates, ranked.

    Ranking is a **bottleneck (max-min) criterion**: a candidate is only as good
    as its tighter of the two band-edge overpotential margins, because both
    half-reactions must run. Ties are broken by stability, then by gap
    (narrower absorbs more of the solar spectrum).

    This deliberately avoids an opaque weighted score -- every column that
    drives the ranking is in the output table for inspection.
    """
    crit = apply_criteria(df, margin=margin, e_form_max=e_form_max)
    out = df[crit["passes_all"]].copy()

    # Overpotential headroom on each half reaction (V). Positive = usable.
    out["headroom_h2_v"] = config.E_H2 - out["cbm_nhe"]
    out["headroom_o2_v"] = out["vbm_nhe"] - config.E_O2
    out["min_headroom_v"] = out[["headroom_h2_v", "headroom_o2_v"]].min(axis=1)

    out = out.sort_values(
        ["min_headroom_v", "e_form", "gap gllbsc"], ascending=[False, True, True]
    ).reset_index(drop=True)
    out.insert(0, "rank", np.arange(1, len(out) + 1))
    return out


def annotate_known(df: pd.DataFrame, formula_col: str = "formula") -> pd.DataFrame:
    """Flag rows whose formula appears in the literature reference set."""
    out = df.copy()
    out["known_photocatalyst"] = out[formula_col].isin(KNOWN_PHOTOCATALYSTS)
    out["literature_note"] = out[formula_col].map(KNOWN_PHOTOCATALYSTS).fillna("")
    return out


def literature_recovery(df: pd.DataFrame, margin: float = 0.0) -> pd.DataFrame:
    """Where does each known photocatalyst land against our criteria?

    This is the sanity check that matters: a screen that rejects every material
    humanity has already demonstrated is a broken screen. Equally, the reasons
    for rejection are informative -- most are rejected for gap overestimation
    by the GLLB-SC functional, not for bad band-edge placement.
    """
    crit = apply_criteria(df, margin=margin)
    rows = []
    for formula, note in sorted(KNOWN_PHOTOCATALYSTS.items()):
        match = df[df["formula"] == formula]
        if len(match) == 0:
            rows.append(
                {
                    "formula": formula,
                    "in_dataset": False,
                    "gap_eV": np.nan,
                    "cbm_V_vs_NHE": np.nan,
                    "vbm_V_vs_NHE": np.nan,
                    "e_form": np.nan,
                    "gap_in_window": False,
                    "straddles": False,
                    "passes_all": False,
                    "note": note,
                }
            )
            continue
        i = match.index[0]
        rows.append(
            {
                "formula": formula,
                "in_dataset": True,
                "gap_eV": float(df.loc[i, "gap gllbsc"]),
                "cbm_V_vs_NHE": float(df.loc[i, "cbm_nhe"]),
                "vbm_V_vs_NHE": float(df.loc[i, "vbm_nhe"]),
                "e_form": float(df.loc[i, "e_form"]),
                "gap_in_window": bool(crit.loc[i, "gap_in_window"]),
                "straddles": bool(crit.loc[i, "straddles"]),
                "passes_all": bool(crit.loc[i, "passes_all"]),
                "note": note,
            }
        )
    return pd.DataFrame(rows)


def surrogate_screening_performance(
    df: pd.DataFrame,
    predicted_gap: np.ndarray,
    test_index: np.ndarray,
    margin: float = 0.0,
) -> Dict[str, float]:
    """How well would the ML surrogate screen, if it replaced DFT for the gap?

    The band edges are taken as known (they are cheap once the gap is known via
    the Butler-Ginley relation, and predicting them is a separate task); only
    the gap is substituted by the model prediction. This isolates the question
    "is the gap model accurate enough to make the 1.5-3.0 eV window call?".
    """
    truth = df.iloc[test_index].copy()
    true_pass = apply_criteria(truth, margin=margin)["passes_all"].values

    pred_frame = truth.copy()
    pred_frame["gap gllbsc"] = predicted_gap
    pred_pass = apply_criteria(pred_frame, margin=margin)["passes_all"].values

    tp = int(np.sum(true_pass & pred_pass))
    fp = int(np.sum(~true_pass & pred_pass))
    fn = int(np.sum(true_pass & ~pred_pass))
    precision = tp / (tp + fp) if (tp + fp) else float("nan")
    recall = tp / (tp + fn) if (tp + fn) else float("nan")
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision == precision and recall == recall and (precision + recall) > 0
        else float("nan")
    )
    return {
        "n_test": int(len(truth)),
        "n_true_candidates": int(true_pass.sum()),
        "n_predicted_candidates": int(pred_pass.sum()),
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }
