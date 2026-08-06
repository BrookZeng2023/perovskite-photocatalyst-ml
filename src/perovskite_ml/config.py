"""Central configuration: physical constants, screening thresholds, paths.

Every magic number used anywhere in this project lives here, with a citation or a
justification. Nothing downstream should hard-code a threshold.
"""
from __future__ import annotations

import os

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_CACHE = os.path.join(REPO_ROOT, "DataCache")
FIGURES = os.path.join(REPO_ROOT, "figures")
RESULTS = os.path.join(REPO_ROOT, "results")

for _d in (DATA_CACHE, FIGURES, RESULTS):
    os.makedirs(_d, exist_ok=True)

DATASET_NAME = "castelli_perovskites"

# --------------------------------------------------------------------------
# Electrochemistry / band-edge physics
# --------------------------------------------------------------------------
# The `vbm` / `cbm` columns of the Castelli dataset are *absolute* band-edge
# energies, i.e. positive numbers measured downward from the vacuum level (eV).
# We verified empirically that `vbm - cbm == gap gllbsc` to within 1e-15 eV for
# every gapped entry, which fixes the sign convention beyond doubt.
#
# Conversion to the electrochemical (NHE) scale uses the IUPAC-recommended
# absolute potential of the standard hydrogen electrode, 4.44 V at 298.15 K:
#     Trasatti, Pure Appl. Chem. 58 (1986) 955.
#
#     E(V vs NHE) = E_abs(eV below vacuum) - 4.44
#
# On the NHE axis, *more positive = more oxidising = deeper in energy*.
NHE_ABSOLUTE_EV = 4.44

# Water redox potentials at pH 0 (V vs NHE)
E_H2 = 0.00   # H+/H2  reduction potential
E_O2 = 1.23   # O2/H2O oxidation potential

# --------------------------------------------------------------------------
# Screening criteria for one-photon overall water splitting
# --------------------------------------------------------------------------
# Band gap window. The 1.23 eV thermodynamic minimum is unusable in practice:
# kinetic overpotentials at both half-reactions plus carrier thermalisation
# losses mean a working single-absorber photocatalyst needs ~1.6-2.0 eV. The
# upper bound is a solar-efficiency argument -- above ~3 eV the material only
# absorbs the UV tail (<5% of the AM1.5G photon flux). Castelli et al. (2012)
# used exactly this 1.5-3.0 eV window, so we adopt it for comparability.
GAP_MIN_EV = 1.5
GAP_MAX_EV = 3.0

# Overpotential headroom demanded beyond the thermodynamic straddle. Castelli
# et al. required the band edges to straddle the redox levels; we additionally
# report a stricter variant with this margin on each side, which is closer to
# what is needed for a working device.
OVERPOTENTIAL_MARGIN_V = 0.20

# Stability proxy. `e_form` is the heat of formation per atom, referenced (for
# oxygen) to the chemical potential of O in water vapour rather than to O2 gas
# -- Castelli et al. chose this deliberately because the target application is
# an aqueous photoelectrochemical cell. NOTE: this is *not* an energy above
# convex hull; the dataset does not provide one. It is a weaker stability
# filter and is described as such in the README.
E_FORM_MAX_EV_PER_ATOM = 0.20   # permissive: "plausibly synthesisable"
E_FORM_STRICT_EV_PER_ATOM = 0.0  # strict: negative heat of formation

# --------------------------------------------------------------------------
# Shannon ionic radii for the anion sublattice (CN = VI, in Angstrom)
# R. D. Shannon, Acta Cryst. A32 (1976) 751.
# --------------------------------------------------------------------------
ANION_RADII = {"O": 1.40, "N": 1.46, "F": 1.33, "S": 1.84}
ANION_CHARGES = {"O": -2, "N": -3, "F": -1, "S": -2}
ANIONS = tuple(sorted(ANION_RADII))

# Bartel et al. (Sci. Adv. 5, eaav0693, 2019) new tolerance factor: tau < 4.18
# predicts a stable perovskite. Reported alongside the Goldschmidt factor.
TAU_PEROVSKITE_MAX = 4.18

# Goldschmidt tolerance factor window conventionally associated with a
# (near-)cubic perovskite.
GOLDSCHMIDT_MIN = 0.825
GOLDSCHMIDT_MAX = 1.06

# --------------------------------------------------------------------------
# ML protocol
# --------------------------------------------------------------------------
RANDOM_SEED = 42
TEST_FRACTION = 0.20
CV_FOLDS = 5

# Active-learning experiment
AL_SEED_SIZE = 100        # initial randomly-labelled pool
AL_BATCH_SIZE = 100       # acquisitions per round
AL_ROUNDS = 20            # number of acquisition rounds
AL_N_SEEDS = 5            # independent repeats, for error bars
AL_POOL_SIZE = 6000       # subsampled pool, keeps the experiment tractable
