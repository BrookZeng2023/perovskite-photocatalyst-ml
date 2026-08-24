# Machine-Learning Screening of Cubic Perovskites for Photocatalytic Water Splitting

Screening 18,928 cubic ABX₃ perovskites for the three properties a single-absorber
water-splitting photocatalyst must have simultaneously: a band gap in the solar
window, band edges that straddle the water redox potentials, and thermodynamic
stability.

> **What this is.** A re-implementation of a two-week undergraduate research
> workshop project (University of Cambridge, Jul–Aug 2023, group of Prof. Bartomeu
> Monserrat), rebuilt from scratch against a public DFT dataset at ~380× the
> original scale. The original code no longer exists.
>
> **What this is not.** New first-principles work. Every band gap, band edge and
> formation energy used here was computed by Castelli *et al.* (2012) and is taken
> as given. The contribution is the feature engineering, the modelling
> methodology, and the screening analysis built on top of that published data.
> Nothing here has been synthesised or measured.

---

## Purpose

Photocatalytic water splitting needs a semiconductor satisfying three *independent*
conditions at once:

1. **Gap magnitude** — above the 1.23 eV thermodynamic minimum with margin for
   kinetic overpotentials and thermalisation losses (≳1.5 eV), yet low enough to
   absorb a useful share of the solar spectrum (≲3.0 eV).
2. **Band-edge straddling** — the CBM must lie *above* H⁺/H₂ (0 V vs NHE) to reduce
   protons and the VBM *below* O₂/H₂O (1.23 V vs NHE) to oxidise water. A perfect
   2 eV gap in the wrong energetic position is useless. This is why the project
   uses a dataset with **absolute band edges**, not just gaps.
3. **Stability** — a catalyst that dissolves is not a catalyst.

The project asks, as the original workshop project did, whether **physically
motivated hand-derived descriptors** add anything over generic composition
statistics — and reports the answer honestly in both directions.

## Status

Complete and fully reproducible. Every number and figure below was produced by
`scripts/run_all.py` on CPython **3.9.25**, in 533 s on a 28-core machine, and is
recorded in [`results/summary.json`](results/summary.json). 81 tests pass.

## Data

[`castelli_perovskites`](https://hackingmaterials.lbl.gov/matminer/dataset_summary.html)
via matminer — 18,928 cubic ABX₃ perovskites, X ∈ {O, N, F, S}, computed with the
GLLB-SC functional (which includes the derivative discontinuity and so gives better
gaps than semilocal DFT), with absolute band-edge positions and heats of formation.

> I. E. Castelli, D. D. Landis, K. S. Thygesen, S. Dahl, I. Chorkendorff,
> T. F. Jaramillo, K. W. Jacobsen, *New cubic perovskites for one- and two-photon
> water splitting using the computational materials repository*,
> **Energy Environ. Sci.** 5 (2012) 9034. [doi:10.1039/C2EE22341D](https://doi.org/10.1039/C2EE22341D)

Downloads on first run into `DataCache/` (git-ignored). No raw data is committed.

### Two dataset facts established before any modelling

**The band-edge sign convention.** The `vbm`/`cbm` columns are documented only as
"absolute value of valence band edge", which is ambiguous — and getting it backwards
would invert every conclusion. Testing rather than assuming:

| hypothesis | median residual |
|---|---|
| edges measured **downward from vacuum** → `vbm − cbm = gap` | **1.1 × 10⁻¹⁵ eV** |
| edges measured upward → `cbm − vbm = gap` | 2.0 eV |

Settled. Conversion to the electrochemical scale uses the IUPAC absolute SHE
potential (Trasatti, *Pure Appl. Chem.* **58** (1986) 955):

```
E(V vs NHE) = E_abs(eV below vacuum) − 4.44
```

**The published gaps are quantised to 0.1 eV** (66 unique values). This bounds the
best achievable MAE at ~0.025 eV — irrelevant next to the errors real models make,
but it means any future model claiming MAE ≪ 0.05 eV here is fitting the rounding.

## Setup

```bash
make setup      # creates .venv, installs pinned requirements.txt
```

Python **3.9-compatible** (no PEP 604 runtime unions, no `match`, no 3.10+ stdlib).
Validated end to end on CPython 3.9.25.

## Run

```bash
make run        # full pipeline, ~9 min -> figures/ + results/
make run-quick  # smaller active-learning experiment, ~4 min
make notebook   # rebuild + execute the narrative notebook
```

## Validate

```bash
make test       # 81 tests, ~5 s
```

Real tests of real logic, not placeholder asserts:

- **Physics** — Goldschmidt/Bartel factors against hand calculations and textbook
  values, charge-balance assignment, Butler–Ginley geometric mean.
- **Screening** — every criterion probed *exactly at* its threshold and either
  side; an explicit test that the band-edge sign convention is not inverted.
- **No leakage** — train/test disjointness; a structural assertion that no
  transformer is ever fitted outside a `Pipeline`; a spy that records every index
  cross-validation trains on and asserts it never touches the test partition; a
  check that the active-learning test set cannot be acquired.
- **Data integrity** — the load-bearing dataset facts above, plus the requirement
  that known photocatalysts land where the experimental literature says.

---

## Results

### The dataset is 96% metallic — which decides the methodology

| | count | fraction |
|---|---|---|
| metallic (gap = 0) | 18,193 | 96.1% |
| semiconducting (gap > 0) | 735 | 3.9% |
| inside the 1.5–3.0 eV window | 216 | 1.14% |

A regressor predicting 0 everywhere therefore scores a deceptively good global R².
**Every regression result below is reported stratified** — globally and on the
semiconductors alone, the latter being where screening decisions are actually made.

![dataset overview](figures/fig01_dataset_overview.png)

### Finding 1 — generic composition descriptors are provably unusable here

The dataset enumerates **both orderings** of every cation pair: `AgAlN₃` (Ag on the
12-coordinate A site) and `AlAgN₃` (Al on it) are separate DFT calculations.
Magpie features are computed from the composition dictionary, so their feature
vectors are **bit-identical** (verified: max difference 0.0).

This is not a technicality. The site assignment dominates the physics:

| pair | gaps |
|---|---|
| CaHfO₃ / HfCaO₃ | **7.0 eV** / 0.0 eV |
| SrHfO₃ / HfSrO₃ | 6.9 eV / 0.0 eV |
| BaHfO₃ / HfBaO₃ | 6.7 eV / 0.0 eV |

CaHfO₃ is the chemically sensible arrangement and a real wide-gap insulator; putting
Hf on the 12-coordinate site is absurd and the calculation returns a metal.

**18,564 of 18,928 rows belong to such pairs.** Any site-blind model must predict one
value for both members, so it pays an **irreducible RMSE of 0.308 eV** however good it
otherwise is. This single fact explains the entire ablation below.

### Finding 2 — the feature ablation

Five feature families, so the win can be attributed rather than just observed. The
`site_resolved` family is the *fair control*: the same 22 Magpie elemental
properties, but evaluated separately on the A site, B site and anion sublattice —
which removes the site-blindness handicap without adding any physics.

The `physical` family carries the Goldschmidt tolerance factor and the octahedral
factor as explicit descriptors rather than leaving crystal chemistry to be inferred
from composition statistics. That choice follows Kieslich, Sun and Cheetham
(*Chem. Sci.* **6**, 3430, 2015), who extend the tolerance-factor approach to
organic–inorganic perovskites and use the resulting t–μ map to enumerate candidate
compositions — the same move this repository is testing against generic descriptors.

Gradient boosting, single stratified held-out test set:

| features | n | RMSE (all) | MAE (semiconductors) | R² (semiconductors) |
|---|---|---|---|---|
| predict-the-mean baseline | – | 0.436 | 1.656 | −1.35 |
| Magpie (site-blind) | 132 | 0.502 | 1.325 | −0.51 |
| site-resolved | 110 | 0.278 | 0.887 | 0.29 |
| **hand-derived physical** | **25** | **0.293** | **0.918** | **0.22** |
| Magpie + physical | 157 | 0.231 | 0.707 | 0.58 |
| site-resolved + physical | 135 | 0.254 | 0.791 | 0.42 |
| **all** | **267** | **0.216** | **0.642** | **0.61** |

![ablation](figures/fig04_feature_ablation.png)

1. **Site-blind Magpie is worse than predicting the mean** (RMSE 0.502 vs 0.436) —
   precisely as the 0.308 eV floor predicts.
2. **25 hand-derived features nearly match 110 site-resolved generic ones**
   (RMSE 0.293 vs 0.278) — a ~4× parameter efficiency, and the direct answer to the
   question the original project posed.
3. **The physics still adds after site resolution is granted** (0.278 → 0.254, and
   0.216 with everything), so the gain is not merely site awareness.

**Cross-validated on the training partition only** (5-fold, best model):
semiconductor MAE **0.692 ± 0.032 eV**, R² **0.614 ± 0.051** — consistent with the
held-out test values, so the single split is not a lucky draw.

#### The counter-evidence, reported

Permuting a whole feature family at once (the correct measure when features are
correlated) tempers the story:

| family | n features | ΔMAE when permuted | ΔMAE per feature |
|---|---|---|---|
| Magpie | 132 | +0.162 eV | 0.00122 |
| site-resolved | 110 | +0.157 eV | 0.00142 |
| hand-derived physical | 25 | +0.064 eV | **0.00255** |

In *absolute* terms the generic families contribute more; **per feature** the
physical descriptors are about twice as informative. Only 3 of the top 20
individual-feature importances are hand-derived. Both readings are true and both
are stated — the honest conclusion is *efficiency*, not dominance.

### Finding 3 — charge balance predicts metallicity from composition alone

Whether a composition admits a neutral closed-shell ionic assignment — pure electron
counting, zero DFT input:

| | P(semiconducting) |
|---|---|
| charge-balanced | **6.05%** |
| not charge-balanced | 0.86% |
| | **7.0× enrichment** |

It ranks 5th of 267 features by permutation importance.

### Finding 4 — metal vs semiconductor classification

The practically important first-stage question. Ranked by PR-AUC because positives
are rare (3.9% base rate):

| features | ROC-AUC | PR-AUC | lift over random |
|---|---|---|---|
| Magpie (site-blind) | 0.945 | 0.331 | 8.5× |
| **hand-derived physical (25)** | 0.966 | **0.791** | 20.4× |
| site-resolved (110) | 0.965 | 0.760 | 19.6× |
| **all (267)** | **0.979** | **0.889** | **22.9×** |

25 physical features beat 132 site-blind Magpie features by 2.4× in PR-AUC.

### Finding 5 — uncertainty quantification, including a failure

![uncertainty](figures/fig07_uncertainty.png)

- **Random-forest ensemble variance is under-confident**: a nominal 90% interval
  covers 99.1%. But predicted σ correlates with realised error at **r = 0.74**, so
  it *ranks* uncertainty well — which is all the active-learning loop needs.
- **Quantile regression degenerates completely on the full space.** Both the 5th and
  95th conditional quantiles predict exactly 0 for every material: **100% of
  intervals have zero width and coverage on semiconductors is 0.0%.** This is
  arithmetic rather than a bug — 96.1% of the target mass is at exactly 0, so the
  unconditional 95th percentile *is* 0 and the pinball loss is minimised by never
  splitting. Restricted to the semiconductors it is well calibrated (**91.2%** at
  nominal 90%) but with wide 2.83 eV intervals: the model correctly reports that it
  does not know much.

### Finding 6 — active learning beats random, 5 seeds out of 5

Fixed non-acquirable test set; identical seed pool across strategies per repeat;
5 independent seeds; mean ± s.d. Discovery target is "gap inside 1.5–3.0 eV"
(216 materials, 1.1% base rate) — the full 4-criterion shortlist is too rare (0.06%)
for a pool this size to give anything but noise, which is why it is not used.

The surrogate is a random forest rather than a Gaussian process. That follows
Liang *et al.* (*npj Comput. Mater.* **7**, 188, 2021), who benchmarked Bayesian
optimisation across five experimental materials-science domains and found random
forests competitive with anisotropic-kernel GPs, both beating the commonly used
isotropic-kernel GP — without the distributional assumptions, and with less initial
hyperparameter tuning to get wrong.

| strategy | final test RMSE | Δ vs random | seeds won | targets found |
|---|---|---|---|---|
| random | 0.416 ± 0.022 | — | 0/5 | 24.6 |
| **uncertainty** | **0.331 ± 0.005** | **−0.085** | **5/5** | **50.2** |
| UCB | 0.333 ± 0.003 | −0.083 | 5/5 | 49.6 |
| greedy | 0.335 ± 0.002 | −0.081 | 5/5 | 49.8 |

![active learning](figures/fig08_active_learning.png)

- **2.0× more in-window materials found at equal DFT budget.**
- **3.0× less DFT budget** to reach random's final discovery count (700 vs 2,100
  labels).

Two caveats. Uncertainty, greedy and UCB are within noise of each other — this pool
is small enough that pure exploitation never gets trapped, so the dataset does not
discriminate between acquisition functions. And the curves saturate near 1,700
labels simply because the strategies have found nearly every target in the pool.

### Finding 7 — the screening result

| stage | remaining |
|---|---|
| all cubic perovskites | 18,928 |
| non-metallic (gap > 0) | 735 |
| gap ≥ 1.5 eV | 355 |
| gap ≤ 3.0 eV | 216 |
| CBM above H⁺/H₂ | 68 |
| VBM below O₂/H₂O | 68 |
| e_form ≤ 0.20 eV/atom | **11** |

![funnel](figures/fig09_screening_funnel.png)

**Shortlist — 11 candidates, 4 of them experimentally established photocatalysts**
(full table: [`results/shortlist.csv`](results/shortlist.csv)). Ranked by *bottleneck*
overpotential headroom: the smaller of the two band-edge margins, since both
half-reactions must run.

| rank | formula | gap (eV) | CBM (V vs NHE) | VBM (V vs NHE) | e_form (eV/atom) | min headroom (V) | known? |
|---|---|---|---|---|---|---|---|
| 1 | SrSnO₃ | 2.9 | −0.721 | 2.169 | 0.00 | 0.721 | |
| 2 | CaSnO₃ | 3.0 | −0.697 | 2.343 | 0.16 | 0.697 | |
| 3 | CsNbO₃ | 2.9 | −0.692 | 2.178 | 0.18 | 0.692 | |
| 4 | SrTaO₂N | 2.1 | −0.436 | 1.714 | 0.00 | 0.436 | ✅ |
| 5 | CaTaO₂N | 2.2 | −0.373 | 1.847 | 0.08 | 0.373 | ✅ |
| 6 | LaTiO₂N | 2.5 | −0.357 | 2.133 | 0.06 | 0.357 | ✅ |
| 7 | BaInO₂F | 2.6 | −0.268 | 2.332 | 0.10 | 0.268 | |
| 8 | BaSnO₃ | 2.5 | −0.235 | 2.305 | −0.08 | 0.235 | |
| 9 | CaGeO₃ | 2.1 | −0.135 | 1.925 | 0.16 | 0.135 | |
| 10 | BaTaO₂N | 2.0 | −0.080 | 1.970 | −0.02 | 0.080 | ✅ |
| 11 | YTaON₂ | 2.3 | −0.053 | 2.247 | 0.14 | 0.053 | |

Demanding an extra 0.2 V of headroom on each edge reduces this to 8
([`results/shortlist_strict.csv`](results/shortlist_strict.csv)).

![shortlist](figures/fig10_shortlist_levels.png)

**The screen independently rediscovers the oxynitride family** — SrTaO₂N, CaTaO₂N,
LaTiO₂N and BaTaO₂N — that experimental photocatalysis converged on for visible-light
water splitting. That is the strongest available evidence the criteria are
implemented correctly, since none of this information entered the pipeline.

![band edges](figures/fig02_band_edge_map.png)

### Sanity check against the literature

Of 15 known photocatalysts, 15 are in the dataset, **11 straddle correctly**, and 4
pass every criterion ([`results/literature_recovery.csv`](results/literature_recovery.csv)).
The failures are informative rather than embarrassing:

- Every classic **UV oxide** — SrTiO₃, NaTaO₃, KTaO₃, BaTiO₃, CaTiO₃, BaZrO₃, SrZrO₃ —
  straddles correctly and is rejected **only** by the 3.0 eV ceiling. Physically
  right for UV-only absorbers, though inflated by GLLB-SC overestimating these gaps
  (SrTiO₃: 4.1 eV here vs ≈3.2 eV measured).
- **LaFeO₃ and BiFeO₃ come out metallic** — a known failure of DFT without
  strong-correlation corrections for late-3d oxides, not a property of the materials.

### Could the ML surrogate replace DFT?

Using out-of-fold predictions, so every material is predicted by a model that never
saw its label (the single held-out split contains only 2 true candidates — far too
few to estimate precision and recall, so it is not used for this):

| | value |
|---|---|
| true candidates | 11 |
| flagged by surrogate | 25 |
| true positives / false positives / false negatives | 11 / 14 / 0 |
| **precision / recall** | **0.44 / 1.00** |

The surrogate narrows 18,928 compositions to 25 for DFT verification — a **757×
reduction with no true candidate lost**. Fourteen false positives cost one DFT run
each to reject. For a screening application that is the right side of the trade-off.

![parity](figures/fig05_parity.png)

---

## Limitations

Stated plainly, because a screening result without its caveats is not a result.

1. **Idealised cubic structures.** Every entry assumes the ideal cubic perovskite.
   Many of these compounds are orthorhombically or tetragonally distorted in
   reality, which changes the gap. Inherited from the source dataset. This most
   likely explains why the stannates (SrSnO₃, CaSnO₃, BaSnO₃) appear here with
   smaller gaps than experiment reports, and those three top-ranked entries should
   be treated with corresponding caution.
2. **Stability is weakly filtered.** `e_form` is a heat of formation (with the
   oxygen reference taken from the chemical potential of O in water vapour — a
   deliberate choice by Castelli *et al.* for aqueous applications), **not** an
   energy above the convex hull; the dataset provides no hull distance. Candidates
   are screening *hypotheses*, not predicted-stable materials. Aqueous (Pourbaix)
   stability is not assessed at all.
3. **GLLB-SC gaps are not experimental gaps** — systematically overestimated for the
   wide-gap oxides here, and qualitatively wrong for the correlated ferrites.
4. **No kinetics.** Overpotential headroom is a thermodynamic proxy; real activity
   depends on carrier mobility, surface states, defects and cocatalysts.
5. **Modest surrogate precision** (0.44), driven by a 0.64 eV semiconductor MAE
   against a 1.5 eV-wide acceptance window.
6. **Ionic radii are incomplete.** This is a combinatorial hypothetical dataset, so
   Shannon's tables lack a CN = XII radius for many A-site assignments (e.g. Rh³⁺
   is never 12-coordinate in reality). Only 6.5% of A-site and 62.8% of B-site
   lookups are exact; the rest fall back through a documented chain. Diagnostic
   flags recording which tier was used are **excluded from every model**, since they
   describe the reference tables rather than the material.

## Outputs

```
figures/     10 committed PNGs (readable on GitHub without running anything)
results/
  summary.json                 every number in this README, machine-readable
  ablation_regression.csv      feature-set x model grid
  ablation_classification.csv  metal/semiconductor grid
  cv_best_model.csv            5-fold CV on the training partition
  group_importance.csv         family-level permutation importance
  permutation_importance.csv   per-feature importance
  uncertainty_calibration.csv  binned calibration table
  active_learning_curves.csv   every campaign, every round, every seed
  active_learning_summary.csv  mean +/- s.d. per strategy per round
  active_learning_final.csv    paired final-round comparison vs random
  screening_funnel.csv         stage-by-stage counts
  shortlist.csv                the 11 candidates, full detail
  shortlist_strict.csv         with 0.2 V extra headroom demanded (8)
  literature_recovery.csv      where each known photocatalyst lands
```

## Repository layout

```
src/perovskite_ml/
  config.py           every threshold and constant, each with a citation
  data.py             loading, caching, A/B site assignment, NHE conversion
  features.py         Magpie + site-resolved + hand-derived physical descriptors
  models.py           model zoo, splitting protocol, stratified metrics
  uncertainty.py      ensemble variance, quantile regression, calibration
  active_learning.py  acquisition strategies and the campaign harness
  screening.py        water-splitting criteria, ranking, literature reference set
  plotting.py         all figures
scripts/
  run_all.py          reproduces every figure and number from scratch
  build_notebook.py   constructs the narrative notebook
notebooks/
  perovskite_photocatalyst_screening.ipynb   executed, outputs saved
tests/                81 tests
```

## Citation

If the underlying data is useful to you, cite the source:

```bibtex
@article{Castelli2012,
  author  = {Castelli, Ivano E. and Landis, David D. and Thygesen, Kristian S.
             and Dahl, S{\o}ren and Chorkendorff, Ib and Jaramillo, Thomas F.
             and Jacobsen, Karsten W.},
  title   = {New cubic perovskites for one- and two-photon water splitting
             using the computational materials repository},
  journal = {Energy Environ. Sci.},
  volume  = {5}, pages = {9034--9043}, year = {2012},
  doi     = {10.1039/C2EE22341D}
}
```

Descriptors and methods used here: Goldschmidt (*Naturwissenschaften* **14**, 477,
1926); Shannon (*Acta Cryst.* **A32**, 751, 1976); Butler & Ginley
(*J. Electrochem. Soc.* **125**, 228, 1978); Trasatti (*Pure Appl. Chem.* **58**,
955, 1986); Ward *et al.* Magpie (*npj Comput. Mater.* **2**, 16028, 2016);
Bartel *et al.* τ (*Sci. Adv.* **5**, eaav0693, 2019); Ward *et al.* matminer
(*Comput. Mater. Sci.* **152**, 60, 2018).

Two methodological choices are taken from specific prior work rather than from
convention, and are cited where they are made:

- **Tolerance and octahedral factors as explicit descriptors** — G. Kieslich,
  S. Sun, A. K. Cheetham, *An extended Tolerance Factor approach for
  organic–inorganic perovskites*, **Chem. Sci.** 6 (2015) 3430.
  [doi:10.1039/C5SC00961H](https://doi.org/10.1039/C5SC00961H)
- **A random forest, not a Gaussian process, as the active-learning surrogate** —
  Q. Liang, A. E. Gongora, Z. Ren, A. Tiihonen, Z. Liu, S. Sun *et al.*,
  *Benchmarking the performance of Bayesian optimization across multiple
  experimental materials science domains*, **npj Comput. Mater.** 7 (2021) 188.
  [doi:10.1038/s41524-021-00656-9](https://doi.org/10.1038/s41524-021-00656-9)
