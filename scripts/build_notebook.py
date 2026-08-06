#!/usr/bin/env python
"""Construct the narrative notebook programmatically, then it is executed by make.

Building the .ipynb from source keeps it reviewable in git diffs and guarantees
the cell structure stays consistent with the modules it calls.
"""
from __future__ import annotations

import os
import sys

import nbformat as nbf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "notebooks", "perovskite_photocatalyst_screening.ipynb")

nb = nbf.v4.new_notebook()
cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip()))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip()))


# ---------------------------------------------------------------- intro
md(
    """
# Machine-Learning Screening of Cubic Perovskites for Photocatalytic Water Splitting

**What this is.** A modern re-implementation of a two-week undergraduate research
workshop project (University of Cambridge, Jul–Aug 2023, group of Prof. Bartomeu
Monserrat), rebuilt from scratch against a public DFT dataset. The original code no
longer exists; this is a re-derivation of the same scientific question at ~380× the
original scale (18,928 compositions rather than ~50).

**What this is not.** New first-principles work. Every band gap, band edge and
formation energy here was computed by Castelli *et al.* (2012) and is used as given.
The contribution is the feature engineering, the modelling methodology, and the
screening analysis built on top.

## The physics

Splitting water photocatalytically requires a semiconductor that satisfies three
independent conditions simultaneously:

1. **Gap magnitude** — above the 1.23 eV thermodynamic minimum, with margin for
   kinetic overpotentials and thermalisation losses (≳1.5 eV), but low enough to
   absorb a useful fraction of sunlight (≲3.0 eV).
2. **Band-edge straddling** — the conduction band minimum must lie *above* the
   H⁺/H₂ level (0 V vs NHE) to reduce protons, and the valence band maximum must lie
   *below* the O₂/H₂O level (1.23 V vs NHE) to oxidise water. A perfect 2 eV gap in
   the wrong place is useless.
3. **Stability** — a catalyst that dissolves is not a catalyst.

The second condition is what makes this a *band-edge* problem rather than a
band-gap problem, and it is why this dataset was chosen: it reports absolute band
edge positions, not just gaps.
"""
)

code(
    """
import os, sys, json, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.abspath(os.path.join("..", "src")))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from perovskite_ml import config, data as dataio, features as feat
from perovskite_ml import models as mdl, screening as scr

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 50)
RESULTS = os.path.join("..", "results")
FIGURES = os.path.join("..", "figures")
print("python", sys.version.split()[0])
"""
)

# ---------------------------------------------------------------- data
md(
    """
## 1. The dataset

`castelli_perovskites` from matminer: 18,928 cubic ABX₃ perovskites with X drawn
from {O, N, F, S}, computed with the GLLB-SC functional, which is designed to give
better band gaps than semilocal DFT by including the derivative discontinuity.

> I. E. Castelli *et al.*, *Energy Environ. Sci.* **5** (2012) 9034.
> [doi:10.1039/C2EE22341D](https://doi.org/10.1039/C2EE22341D)
"""
)

code(
    """
df = dataio.load_processed()
summary = dataio.summarise(df)
for k, v in summary.items():
    print(f"{k:>28}: {v}")
df[["formula", "gap gllbsc", "vbm", "cbm", "e_form", "A_site", "B_site"]].head()
"""
)

md(
    """
### 1.1 Establishing the band-edge sign convention

This is the single most important thing to get right in the whole project: if the
convention is inverted, every screening conclusion flips. The `vbm`/`cbm` columns
are documented only as "absolute value of valence band edge", which is ambiguous.

Rather than assume, we test it. If the edges are absolute energies measured
*downward from vacuum*, then `vbm - cbm` must equal the gap. If they were measured
upward, `cbm - vbm` would.
"""
)

code(
    """
gapped = df[df["gap gllbsc"] > 0]
resid_down = ((gapped["vbm"] - gapped["cbm"]) - gapped["gap gllbsc"]).abs()
resid_up   = ((gapped["cbm"] - gapped["vbm"]) - gapped["gap gllbsc"]).abs()

print(f"|vbm - cbm - gap|:  median {resid_down.median():.2e}   max {resid_down.max():.4f}")
print(f"|cbm - vbm - gap|:  median {resid_up.median():.2e}   max {resid_up.max():.4f}")
print()
print("Unique gap values:", len(np.unique(df['gap gllbsc'])), "-> the gap column is quantised to 0.1 eV,")
print("which is why the residual above is bounded by half a quantum (0.05 eV) rather than 0.")
"""
)

md(
    """
The median residual is ~10⁻¹⁵ eV for `vbm - cbm` and ~2 eV for the reverse. The
convention is settled: **these are absolute energies below vacuum**, so

$$E(\\text{V vs NHE}) = E_\\text{abs}(\\text{eV below vacuum}) - 4.44$$

using the IUPAC absolute potential of the standard hydrogen electrode
(Trasatti, *Pure Appl. Chem.* **58** (1986) 955).

A second finding falls out: the published gaps are **quantised to 0.1 eV**. That
bounds the best achievable MAE at ~0.025 eV — far below anything our models reach,
so it is not a limiting factor, but it does mean a future model claiming MAE ≪ 0.05
eV on this target would be fitting the rounding rather than the physics.

### 1.2 Independent validation against known photocatalysts

A sign convention that passes an algebraic check can still be physically wrong.
The decisive test is whether materials humanity has already demonstrated land where
the experimental literature says they should.
"""
)

code(
    """
known = ["SrTiO3", "NaTaO3", "BaTaO2N", "SrTaO2N", "LaTiO2N"]
check = df[df["formula"].isin(known)][["formula", "gap gllbsc", "cbm_nhe", "vbm_nhe", "e_form"]]
check = check.assign(straddles=lambda d: (d["cbm_nhe"] <= 0) & (d["vbm_nhe"] >= 1.23))
check.round(3)
"""
)

md(
    """
Every one straddles the redox window, and the oxynitrides come out at 2.0–2.5 eV —
squarely in the visible, exactly as measured experimentally (BaTaO₂N ≈ 1.9 eV,
SrTaO₂N ≈ 2.1 eV, LaTiO₂N ≈ 2.1 eV). The convention is correct.

## 2. Exploratory analysis: the dataset is 96% metallic
"""
)

code(
    """
gap = df["gap gllbsc"]
print(f"metallic (gap = 0):            {(gap<=0).sum():>6,}  ({(gap<=0).mean():.1%})")
print(f"semiconducting (gap > 0):      {(gap>0).sum():>6,}  ({(gap>0).mean():.1%})")
print(f"inside the 1.5-3.0 eV window:  {((gap>=1.5)&(gap<=3.0)).sum():>6,}  ({((gap>=1.5)&(gap<=3.0)).mean():.2%})")
"""
)

md(
    """
This dominates every modelling decision that follows. A regressor that predicts
0 everywhere scores a deceptively respectable global R², so **every regression result
in this project is reported stratified** — globally, and on the semiconductors alone,
which is where screening decisions are actually made.

![dataset overview](../figures/fig01_dataset_overview.png)

## 3. Feature engineering

Two families, deliberately kept separable so they can be ablated against each other.

**Generic:** matminer's Magpie `ElementProperty` — 132 composition statistics.

**Hand-derived physical descriptors** (the intellectual centrepiece, and what the
original workshop project was explicitly about):

| descriptor | physics |
|---|---|
| Goldschmidt tolerance factor $t=\\frac{r_A+r_X}{\\sqrt2\\,(r_B+r_X)}$ | perovskite geometric stability |
| octahedral factor $\\mu = r_B/r_X$ | BX₆ octahedron stability |
| Bartel τ | modern replacement for $t$ (*Sci. Adv.* **5**, eaav0693) |
| electronegativity differences | ionicity of each sublattice |
| geometric-mean Mulliken electronegativity | **Butler–Ginley** absolute band-edge model |
| charge balance | electron counting → filled valence band |

### 3.1 Validating the descriptors against textbook chemistry

Before using them, check them against values that can be looked up independently.
"""
)

code(
    """
rows = []
for a, b, x, name in [("Sr","Ti",{"O":1.0},"SrTiO3"), ("Ba","Ti",{"O":1.0},"BaTiO3"),
                      ("Ca","Ti",{"O":1.0},"CaTiO3"), ("Na","Ta",{"O":1.0},"NaTaO3"),
                      ("Ba","Ta",{"O":2/3,"N":1/3},"BaTaO2N")]:
    d = feat.physical_features_for(a, b, x)
    rows.append({"formula": name, "t": d["goldschmidt_t"], "mu": d["octahedral_factor"],
                 "tau": d["tau_bartel"], "ox_A": int(d["ox_A"]), "ox_B": int(d["ox_B"]),
                 "chi_geom": d["chi_geometric_mean"]})
pd.DataFrame(rows).round(4)
"""
)

md(
    """
These reproduce the textbook values: SrTiO₃ gives *t* = 1.0016 (the archetypal ideal
cubic perovskite), BaTiO₃ *t* > 1 (consistent with its tetragonal ferroelectric
distortion), CaTiO₃ *t* < 1 (orthorhombic — the mineral perovskite itself). Oxidation
states charge-balance correctly, including Ba²⁺Ta⁵⁺ against the mixed O₂N³⁻ sublattice.

### 3.2 A problem with generic descriptors: they are blind to the A/B site

The dataset enumerates **both orderings** of every cation pair — `AgAlN₃` (Ag on the
12-coordinate A site) and `AlAgN₃` (Al on it) are two separate DFT calculations. But
Magpie features are computed from the composition *dictionary*, which is identical
for both.
"""
)

code(
    """
from pymatgen.core import Composition
from matminer.featurizers.composition import ElementProperty

ep = ElementProperty.from_preset("magpie")
f1 = np.array(ep.featurize(Composition("AgAlN3")))
f2 = np.array(ep.featurize(Composition("AlAgN3")))
print(f"AgAlN3 vs AlAgN3 -- identical Magpie vectors: {np.allclose(f1, f2)}  (max diff {np.abs(f1-f2).max()})")

# How much does the site assignment actually matter physically?
key = ["_".join(sorted([a,b])) + f"|{o:.3f}_{n:.3f}_{ff:.3f}_{s:.3f}"
       for a,b,o,n,ff,s in zip(df.A_site, df.B_site, df.frac_O, df.frac_N, df.frac_F, df.frac_S)]
tmp = pd.DataFrame({"key": key, "gap": df["gap gllbsc"].values})
g = tmp.groupby("key")["gap"].agg(["min","max","size"])
pairs = g[g["size"] == 2]
delta = pairs["max"] - pairs["min"]
floor = np.sqrt(((delta/2)**2).sum() * 2 / len(df))

print(f"\\nA/B-swapped pairs: {len(pairs):,} ({2*len(pairs):,} of {len(df):,} rows)")
print(f"pairs whose gaps differ:        {(delta>0).sum():,}")
print(f"pairs differing by over 1 eV:   {(delta>1).sum():,}")
print(f"largest disagreement:           {delta.max():.1f} eV")
print(f"\\n=> irreducible RMSE floor for ANY site-blind model: {floor:.4f} eV")
"""
)

code(
    """
worst = delta.sort_values(ascending=False).head(4)
for k, v in worst.items():
    r = df[np.array(key) == k][["formula", "gap gllbsc"]]
    print(f"  delta = {v:.1f} eV   " + "   ".join(f"{f}: {gv:.1f} eV" for f, gv in zip(r.formula, r['gap gllbsc'])))
"""
)

md(
    """
**CaHfO₃ has a 7.0 eV gap; HfCaO₃ has none at all.** Same composition, swapped sites.
CaHfO₃ is the chemically sensible arrangement and a real wide-gap insulator; putting
Hf on the 12-coordinate site is chemically absurd and the calculation returns a metal.

Because 18,564 of 18,928 rows belong to such pairs, any model that cannot see the
site assignment is forced to predict one value for both members, and pays an
**irreducible RMSE of 0.308 eV** no matter how good it otherwise is. This single
observation explains the ablation result in the next section.

To make the comparison fair, we add a third feature family — `site_resolved` — which
takes the *same* Magpie elemental properties but evaluates them separately on the A
site, the B site and the anion sublattice. Anything the hand-derived physical
descriptors still add on top of that is attributable to physics rather than to site
awareness alone.

### 3.3 Charge balance predicts metallicity

A purely compositional, zero-DFT descriptor: does the formula admit a neutral
closed-shell ionic assignment?
"""
)

code(
    """
phys = feat.build_physical_features(df)
bal = phys["charge_balanced"].astype(bool).values
metal = df["is_metal"].values
p_bal, p_unbal = (~metal[bal]).mean(), (~metal[~bal]).mean()
print(f"P(semiconducting | charge-balanced)   = {p_bal:.4f}")
print(f"P(semiconducting | not balanced)      = {p_unbal:.4f}")
print(f"enrichment                            = {p_bal/p_unbal:.1f}x")
"""
)

md(
    """
Charge-balanced compositions are **7× more likely to be semiconducting** — the
classical electron-counting argument for a filled valence band, recovered from
composition alone.

## 4. Band-gap regression: the feature ablation

Protocol: one stratified held-out test set (20%), never touched for model selection;
cross-validation on the training partition only; all preprocessing inside sklearn
`Pipeline`s so nothing is fitted across a fold boundary. Results loaded from
`scripts/run_all.py`.
"""
)

code(
    """
ab = pd.read_csv(os.path.join(RESULTS, "ablation_regression.csv"))
view = ab[ab.model != "dummy"][["feature_set","n_features","model","all_rmse","all_r2","gapped_mae","gapped_r2"]]
view.sort_values(["feature_set","model"]).round(4)
"""
)

md(
    """
![ablation](../figures/fig04_feature_ablation.png)

The headline numbers, all gradient boosting:

| features | n | RMSE (all) | MAE (semiconductors) | R² (semiconductors) |
|---|---|---|---|---|
| Magpie (site-blind) | 132 | 0.502 | 1.325 | −0.51 |
| site-resolved | 110 | 0.278 | 0.887 | 0.29 |
| **hand-derived physical** | **25** | **0.293** | **0.918** | **0.22** |
| Magpie + physical | 157 | 0.231 | 0.707 | 0.58 |
| **all** | **267** | **0.216** | **0.642** | **0.61** |

Three conclusions, and the second is the interesting one:

1. **Site-blind Magpie fails outright** — worse than predicting the mean (negative
   R²), exactly as the 0.308 eV floor predicts.
2. **25 hand-derived physical features nearly match 110 site-resolved generic ones.**
   That is a ~4× parameter efficiency, and it is the answer to the question the
   original project posed.
3. **The physics still adds after site-resolution is granted** (0.278 → 0.254 RMSE
   for site+physical, and 0.216 for everything). So the gain is not merely site
   awareness — the tolerance factors, charge balance and Butler–Ginley term carry
   information the elemental statistics do not.

### 4.1 Honest counterpoint: group importance

Ablation says the physical family is efficient. Permutation importance, permuting a
whole family at once (the right measure when features are heavily correlated), gives
a more tempered picture.
"""
)

code(
    """
gi = pd.read_csv(os.path.join(RESULTS, "group_importance.csv"))
gi["importance_per_feature"] = gi["importance_mean"] / gi["n_features"]
gi[["group","n_features","importance_mean","importance_std","importance_per_feature"]].round(5)
"""
)

md(
    """
In *absolute* terms the two generic families contribute more than the physical one
(+0.162 and +0.157 eV MAE when permuted, vs +0.064 eV). **Per feature**, the physical
descriptors are roughly twice as informative. Both statements are true and the
README reports both; claiming only the flattering one would be misleading.

## 5. Metal vs semiconductor classification

With 96% metals, the practically important first-stage question is a classification:
*is this composition a semiconductor at all?* Ranked by PR-AUC, since positives are rare.
"""
)

code(
    """
cl = pd.read_csv(os.path.join(RESULTS, "ablation_classification.csv"))
cl[cl.model=="gradient_boosting"][["feature_set","roc_auc","pr_auc","pr_auc_lift","balanced_accuracy"]].round(4)
"""
)

md(
    """
The best model reaches **ROC-AUC 0.979, PR-AUC 0.889 against a 3.9% base rate** — a
22.9× lift. Note again that 25 physical features (PR-AUC 0.791) comfortably beat 132
site-blind Magpie features (0.331).

## 6. Uncertainty quantification

![uncertainty](../figures/fig07_uncertainty.png)
"""
)

code(
    """
s = json.load(open(os.path.join(RESULTS, "summary.json")))
u = s["uncertainty"]
print(f"RF ensemble, nominal 90% interval -> actual coverage {u['ensemble_90pct_coverage']:.1%}")
print(f"correlation between predicted sigma and |error|:      {u['corr_std_vs_abserr']:.3f}")
print()
print("Quantile regression on the FULL space:")
print(f"  fraction of zero-width intervals: {u['quantile_fullspace_degenerate']['fraction_zero_width']:.0%}")
print(f"  coverage on semiconductors:       {u['quantile_fullspace_coverage_gapped']:.1%}")
print()
print("Quantile regression on semiconductors only:")
print(f"  coverage {u['quantile_gapped_only_coverage']:.1%} (nominal 90%), mean width {u['quantile_gapped_only_mean_width_eV']:.2f} eV")
"""
)

md(
    """
Two findings, one of them a documented failure:

- **The random-forest ensemble is under-confident**: a nominal 90% interval covers
  99.1%. But σ correlates with realised error at r = 0.74, so it *ranks* uncertainty
  well even though it is not calibrated in absolute terms — which is all the active
  learning loop needs.
- **Quantile regression degenerates completely on the full space.** Both the 5th and
  95th conditional quantiles predict exactly 0 for every material, giving zero-width
  intervals and 0% coverage on semiconductors. This is arithmetic, not a bug: 96.1%
  of the target mass sits at exactly 0, so the unconditional 95th percentile *is* 0
  and the pinball loss is minimised by never splitting. Restricted to the
  semiconductors, where the target has real spread, it is well calibrated (91.2% at
  nominal 90%) but the intervals are wide (2.83 eV) — the model correctly reports
  that it does not know much.

## 7. Active learning

The question that matters for a self-driving lab: given a fixed DFT budget, does
choosing what to compute next by model uncertainty beat choosing at random?

Protocol: fixed test set that is never acquirable; identical seed pool across
strategies for each repeat; 5 independent seeds; mean ± s.d. reported. The discovery
target is "gap inside the 1.5–3.0 eV window" (216 of 18,928, a 1.1% base rate) — the
full 4-criterion shortlist is too rare (0.06%) for a pool of this size to give
anything but noise, and we say so rather than reporting a noisy curve.
"""
)

code(
    """
alf = pd.read_csv(os.path.join(RESULTS, "active_learning_final.csv"))
alf[["strategy","final_rmse_mean","final_rmse_std","rmse_delta_vs_random_mean",
     "rmse_wins_vs_random","final_targets_mean","targets_delta_vs_random_mean","n_seeds"]].round(4)
"""
)

code(
    """
als = pd.read_csv(os.path.join(RESULTS, "active_learning_summary.csv"))
piv = als.pivot(index="n_labelled", columns="strategy", values="targets_mean")
final_random = piv["random"].iloc[-1]
reach = piv[piv["uncertainty"] >= final_random].index.min()
print(f"random acquisition finds {final_random:.1f} targets after {int(piv.index[-1])} labels")
print(f"uncertainty sampling reaches that same count after {int(reach)} labels")
print(f"  -> {piv.index[-1]/reach:.1f}x reduction in DFT budget for equal discovery")
print(f"  -> {piv['uncertainty'].iloc[-1]/final_random:.1f}x more targets at equal budget")
piv.iloc[::4].round(1)
"""
)

md(
    """
![active learning](../figures/fig08_active_learning.png)

**Active learning wins decisively, 5 seeds out of 5.** At equal budget it finds
2.0× as many in-window materials as random; to reach the same discovery count it
needs 3× fewer DFT calculations. Test RMSE drops from 0.416 to 0.331 eV.

Two honest caveats. First, uncertainty, greedy and UCB perform within noise of each
other here — the pool is small enough that pure exploitation does not get trapped, so
this dataset does not discriminate between acquisition functions. Second, the curves
saturate around 1,700 labels simply because the strategies have found essentially
every target in the pool.

## 8. Screening the full space
"""
)

code(
    """
funnel = scr.screening_funnel(df)
funnel
"""
)

code(
    """
shortlist = scr.annotate_known(scr.rank_candidates(df))
shortlist[["rank","formula","gap gllbsc","cbm_nhe","vbm_nhe","e_form",
           "min_headroom_v","known_photocatalyst"]].round(3)
"""
)

md(
    """
![shortlist](../figures/fig10_shortlist_levels.png)

**11 candidates survive all four criteria, and 4 of them are experimentally
established visible-light water-splitting photocatalysts** — SrTaO₂N, CaTaO₂N,
LaTiO₂N and BaTaO₂N. The screen rediscovers the oxynitride family that experimental
photocatalysis converged on independently, which is the strongest available evidence
that the criteria are implemented correctly.

### 8.1 Where do the known photocatalysts land?
"""
)

code(
    """
lit = scr.literature_recovery(df)
lit[["formula","in_dataset","gap_eV","cbm_V_vs_NHE","vbm_V_vs_NHE","gap_in_window","straddles","passes_all"]].round(3)
"""
)

md(
    """
This table is more informative than the shortlist itself. Every classic UV oxide —
SrTiO₃, NaTaO₃, KTaO₃, BaTiO₃, CaTiO₃, BaZrO₃, SrZrO₃ — **straddles correctly** and is
rejected *only* by the 3.0 eV ceiling. That is the physically right outcome for
UV-only absorbers, but it is inflated by GLLB-SC overestimating these gaps
(SrTiO₃: 4.1 eV here vs ≈3.2 eV measured).

Two ferrites, LaFeO₃ and BiFeO₃, come out metallic. This is a known failure of DFT
without strong-correlation corrections for late-3d oxides, not a property of the
materials.

### 8.2 Could the ML surrogate have replaced DFT?

Using out-of-fold predictions, so every material is predicted by a model that never
saw its label.
"""
)

code(
    """
ss = s["surrogate_screening_oof"]
for k, v in ss.items():
    print(f"{k:>24}: {v:.3f}" if isinstance(v, float) else f"{k:>24}: {v}")
print(f"\\nScreening {ss['n_test']:,} compositions down to {ss['n_predicted_candidates']} for DFT verification")
print(f"= a {ss['n_test']/ss['n_predicted_candidates']:.0f}x reduction, at recall {ss['recall']:.0%}")
"""
)

md(
    """
The surrogate flags 25 compositions and **captures all 11 true candidates
(recall 1.00, precision 0.44)**. For a screening application that is the right
trade-off: a 757× reduction in the number of expensive calculations, with no true
candidate lost. Fourteen false positives cost one DFT run each to reject.

![band edges](../figures/fig02_band_edge_map.png)

## 9. Limitations

Stated plainly, because a screening result without its caveats is not a result.

1. **Idealised cubic structures.** Every entry assumes the ideal cubic perovskite.
   Many of these compounds are orthorhombically or tetragonally distorted in reality,
   which changes the gap. This is a limitation inherited from the source dataset.
   It is most likely responsible for the stannates (SrSnO₃, CaSnO₃, BaSnO₃) appearing
   with smaller gaps here than experiment reports.
2. **Stability is weakly filtered.** `e_form` is a heat of formation, not an energy
   above the convex hull; the dataset provides no hull distance. Candidates are
   screening *hypotheses*, not predicted-stable materials. Aqueous (Pourbaix)
   stability is not assessed at all.
3. **The GLLB-SC gap is not the experimental gap.** It systematically overestimates
   for the wide-gap oxides here and fails for the correlated ferrites.
4. **No kinetics.** Overpotential headroom is a thermodynamic proxy; real activity
   depends on carrier mobility, surface states and cocatalysts.
5. **Surrogate precision is modest** (0.44), driven by a gapped-subset MAE of
   0.64 eV against a 1.5 eV-wide acceptance window.

## 10. Summary

- Verified the band-edge sign convention from first principles and validated it
  against five experimentally known photocatalysts.
- Showed that composition-averaged descriptors are **provably** unable to model this
  dataset, with a quantified irreducible error floor of 0.308 eV.
- Built 25 physically-motivated descriptors that match 110 generic site-resolved ones
  and beat 132 site-blind ones by a wide margin.
- Reported the counter-evidence too: per-family permutation importance favours the
  generic descriptors in absolute terms.
- Demonstrated active learning beating random 5/5 seeds — 3× less DFT for equal
  discovery — and documented the complete failure of quantile regression on this
  zero-inflated target.
- Recovered 11 candidates including 4 experimentally established photocatalysts.
"""
)

nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": sys.version.split()[0]},
}

os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w") as fh:
    nbf.write(nb, fh)
print("wrote", OUT, "with", len(cells), "cells")
