"""Dataset loading, caching, and site assignment for the Castelli perovskites.

The raw download is cached under DataCache/ (git-ignored). Nothing in this
module fabricates or imputes a physical quantity: every column returned here is
either taken verbatim from the published DFT dataset or is a deterministic,
documented transformation of it.
"""
from __future__ import annotations

import os
import re
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from . import config

_FORMULA_TOKEN = re.compile(r"([A-Z][a-z]?)(\d*)")


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------
def load_raw(data_home: Optional[str] = None) -> pd.DataFrame:
    """Load the raw `castelli_perovskites` dataset, downloading on first use.

    Reference
    ---------
    I. E. Castelli, D. D. Landis, K. S. Thygesen, S. Dahl, I. Chorkendorff,
    T. F. Jaramillo, K. W. Jacobsen, "New cubic perovskites for one- and
    two-photon water splitting using the computational materials repository",
    Energy Environ. Sci. 5 (2012) 9034. doi:10.1039/C2EE22341D
    """
    from matminer.datasets import load_dataset

    data_home = data_home or config.DATA_CACHE
    os.makedirs(data_home, exist_ok=True)
    return load_dataset(config.DATASET_NAME, data_home=data_home)


# --------------------------------------------------------------------------
# Site assignment
# --------------------------------------------------------------------------
def parse_formula(formula: str) -> Tuple[str, str, Dict[str, float]]:
    """Assign A and B sites from the ordered `formula` string.

    This is the *authoritative* assignment used throughout the project, and the
    choice deserves justification.

    Castelli et al. built this dataset as a combinatorial enumeration over
    (A, B, X) and the ``formula`` column preserves that A-then-B ordering. Both
    orderings of a cation pair are present as separate DFT calculations -- e.g.
    both ``AgAlN3`` (Ag on the 12-coordinate site) and ``AlAgN3`` (Al on it) --
    and they are genuinely different materials with different energies.

    The obvious alternative is to read the sites off the relaxed geometry
    (see :func:`assign_ab_sites`). We cross-checked the two: they agree for
    **97.3%** of the 18,928 entries. The 516 disagreements are precisely the
    chemically inverted enumerations -- ``BCsON2``, ``YKON2``, ``SiNaON2`` --
    where the small cation was placed on the A site, the cell relaxes far from
    the ideal cubic arrangement, and the "6 anions at a/2 vs 12 at a/sqrt(2)"
    definition stops being meaningful.

    Using geometry there would collapse each swapped pair onto one identical
    feature vector while leaving two different targets: that both destroys
    information and creates a train/test leakage path. Formula order avoids
    both, so it wins.

    Returns
    -------
    (a_symbol, b_symbol, anion_fractions)
    """
    tokens: List[Tuple[str, int]] = []
    for sym, count in _FORMULA_TOKEN.findall(formula):
        if sym:
            tokens.append((sym, int(count) if count else 1))

    cations = [s for s, _ in tokens if s not in config.ANION_RADII]
    if len(cations) != 2:
        raise ValueError(
            "Expected exactly 2 cations in {!r}, found {}".format(formula, cations)
        )

    anion_counts: Dict[str, float] = {}
    for sym, count in tokens:
        if sym in config.ANION_RADII:
            anion_counts[sym] = anion_counts.get(sym, 0.0) + count

    total = sum(anion_counts.values())
    if total <= 0:
        raise ValueError("No anions found in {!r}".format(formula))

    return cations[0], cations[1], {k: v / total for k, v in anion_counts.items()}


def assign_ab_sites(structure) -> Tuple[str, str, Dict[str, float]]:
    """Identify the A (12-coordinate) and B (6-coordinate, octahedral) cations.

    In this dataset's cubic ABX3 cells the B cation sits at the body centre
    surrounded by six anions at ~a/2, while the A cation sits at the origin
    with twelve anions at ~a/sqrt(2). Some cells carry a small ferroelectric-
    like displacement of the B cation, so we assign by *mean cation-anion
    distance* rather than by fractional coordinate: the cation with the shorter
    mean distance to the anion sublattice is B.

    Returns
    -------
    (a_symbol, b_symbol, anion_fractions)
    """
    anion_idx, cation_idx = [], []
    for i, site in enumerate(structure):
        if str(site.specie) in config.ANION_RADII:
            anion_idx.append(i)
        else:
            cation_idx.append(i)

    if len(cation_idx) != 2 or not anion_idx:
        raise ValueError(
            "Expected exactly 2 cations and >=1 anion, got {} / {}".format(
                len(cation_idx), len(anion_idx)
            )
        )

    mean_d = {}
    for ci in cation_idx:
        mean_d[ci] = float(
            np.mean([structure.get_distance(ci, ai) for ai in anion_idx])
        )

    b_idx = min(mean_d, key=lambda k: mean_d[k])
    a_idx = [c for c in cation_idx if c != b_idx][0]

    counts: Dict[str, float] = {}
    for ai in anion_idx:
        sym = str(structure[ai].specie)
        counts[sym] = counts.get(sym, 0.0) + 1.0
    total = sum(counts.values())
    fractions = {k: v / total for k, v in counts.items()}

    return str(structure[a_idx].specie), str(structure[b_idx].specie), fractions


# --------------------------------------------------------------------------
# Derived electrochemical columns
# --------------------------------------------------------------------------
def add_derived_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Add NHE-referenced band edges, A/B site labels and anion fractions."""
    out = df.copy()

    # Absolute (below-vacuum) -> electrochemical scale.
    out["vbm_nhe"] = out["vbm"] - config.NHE_ABSOLUTE_EV
    out["cbm_nhe"] = out["cbm"] - config.NHE_ABSOLUTE_EV
    out["is_metal"] = out["gap gllbsc"] <= 0.0

    a_syms, b_syms = [], []
    frac_cols = {a: [] for a in config.ANIONS}
    for formula in out["formula"]:
        a_sym, b_sym, fracs = parse_formula(formula)
        a_syms.append(a_sym)
        b_syms.append(b_sym)
        for a in config.ANIONS:
            frac_cols[a].append(fracs.get(a, 0.0))

    out["A_site"] = a_syms
    out["B_site"] = b_syms
    for a in config.ANIONS:
        out["frac_" + a] = frac_cols[a]

    return out


def load_processed(data_home: Optional[str] = None, cache: bool = True) -> pd.DataFrame:
    """Load the dataset with derived columns, caching the processed frame.

    The `structure` column is dropped from the cache (pickled Structures are
    large and version-fragile); everything downstream needs only the scalar
    columns plus A/B site labels.
    """
    cache_path = os.path.join(config.DATA_CACHE, "processed_perovskites.parquet")
    if cache and os.path.exists(cache_path):
        return pd.read_parquet(cache_path)

    df = add_derived_columns(load_raw(data_home))
    df = df.drop(columns=["structure"])
    if cache:
        try:
            df.to_parquet(cache_path, index=False)
        except Exception:
            pass  # parquet engine optional; recompute is cheap enough
    return df


# --------------------------------------------------------------------------
# Summary used by the EDA step and the README
# --------------------------------------------------------------------------
def summarise(df: pd.DataFrame) -> Dict[str, object]:
    gap = df["gap gllbsc"]
    return {
        "n_total": int(len(df)),
        "n_metallic": int((gap <= 0).sum()),
        "n_gapped": int((gap > 0).sum()),
        "frac_gapped": float((gap > 0).mean()),
        "n_in_solar_window": int(
            ((gap >= config.GAP_MIN_EV) & (gap <= config.GAP_MAX_EV)).sum()
        ),
        "gap_max": float(gap.max()),
        "gap_mean_gapped": float(gap[gap > 0].mean()),
        "n_missing_values": int(df.isna().sum().sum()),
        "n_unique_A": int(df["A_site"].nunique()),
        "n_unique_B": int(df["B_site"].nunique()),
        "e_form_min": float(df["e_form"].min()),
        "e_form_max": float(df["e_form"].max()),
    }
