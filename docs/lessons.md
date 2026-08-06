# Project lessons

Things this project got wrong first, or that cost real time to establish. Recorded
so they are not rediscovered.

## 1. Composition-averaged descriptors are silently wrong for site-ordered datasets

The first ablation showed Magpie performing *worse than predicting the mean*
(RMSE 0.502 vs 0.436). The instinct is to assume a bug in the pipeline.

It was not a bug. This dataset enumerates both A/B orderings of every cation pair
as separate DFT calculations, and `Composition("AgAlN3") == Composition("AlAgN3")`,
so Magpie emits bit-identical vectors for materials whose gaps differ by up to
7.0 eV (CaHfO₃ 7.0 eV vs HfCaO₃ 0.0 eV).

**Lesson.** Before blaming the model, compute the *irreducible* error the feature
representation forces. Here it is 0.308 eV — derived by noting that a site-blind
predictor can do no better than the pair mean, so it pays `((g₁−g₂)/2)²` on each
member. That number explained the entire result and became a figure annotation.

**Generalises to:** any dataset with symmetry-inequivalent orderings of the same
composition — site-ordered alloys, polymorphs, doped variants, magnetic orderings.
Always check whether the featuriser can distinguish rows that the target distinguishes.

## 2. Beating a weak baseline is not a result — build the fair control

The hand-derived physical features beat Magpie enormously. That comparison is not
fair, because the physical features know the A/B site assignment and Magpie does not.
A referee would say so immediately.

Fix: a `site_resolved` family carrying the *same* Magpie elemental properties,
evaluated separately on A, B and X sublattices. It closes most of the gap
(RMSE 0.502 → 0.278), which correctly reassigns most of the credit to site
resolution rather than to physics — while still leaving a genuine physics
contribution (0.278 → 0.254 when the physical features are added on top).

**Lesson.** When a hand-built representation beats a generic one, find the cheapest
modification of the generic one that removes the handicap, and report against *that*.

## 3. Metrics must be stratified when the target is zero-inflated

96.1% of gaps are exactly 0. A model predicting 0 everywhere gets a respectable
global R². The best model's global R² is 0.756 but its R² on the semiconductors —
the only rows where screening decisions happen — is 0.611, and its MAE there is
0.642 eV rather than the global 0.064 eV. Reporting only the global figure would
overstate accuracy by a factor of ten.

## 4. Quantile regression cannot work on a heavily zero-inflated target

Fitting the 5th/95th conditional quantiles on the full space produced zero-width
intervals everywhere and 0% coverage on the semiconductors. Not a bug: with 96.1%
of the mass at exactly 0, the unconditional 95th percentile *is* 0, so the pinball
loss is minimised by the constant model and no split is ever made.

**Lesson.** Check the base rate against the quantile level before fitting. If
`P(Y = y₀) > q`, the q-th quantile model is degenerate by construction. The fix is
to condition (fit on the gapped subset) or move the quantile (0.99). Both the
failure and the fix are reported rather than hidden.

## 5. A held-out split can be too small to measure the thing you care about

The 20% test set contains only **2** of the 11 true screening candidates. Precision
and recall computed on that are meaningless. Out-of-fold prediction over the whole
dataset gives an honest prediction for every material — no label ever used to
predict itself — and evaluates against all 11.

**Lesson.** When the quantity of interest is rarer than the test set can resolve,
switch to out-of-fold prediction rather than reporting a number with n = 2.

## 6. Single-feature permutation importance is diluted by correlation

With 267 features, many strongly correlated (Magpie's mean/range/avdev of the same
property; radii feeding both the tolerance and the octahedral factor), permuting one
feature lets the model read the same information from a correlated twin. Importance
collapses toward zero for every member of a correlated block.

Permuting whole families at once gives the interpretable answer, and it is the one
that produced the honest counter-evidence in the README: in absolute terms the
generic families matter more; per feature the physical ones matter about twice as
much.

## 7. Trust the tests over the narrative

Three tests failed on first run, and all three were the *test* being wrong in an
instructive way:

- **Band-edge residual tolerance.** Expected `vbm − cbm == gap` to machine
  precision; it fails for 231 rows. Cause: the gap column is quantised to 0.1 eV
  while the edges carry full precision, so the residual is bounded by half a
  quantum (0.05 eV). Real dataset property, now asserted explicitly.
- **A false physics claim.** Asserted that gap ≥ 1.5 eV plus CBM ≤ 0 V implies
  VBM ≥ 1.23 V. False: since VBM = CBM + gap, a *more reducing* CBM pushes the VBM
  *up* toward the oxygen level. The empirical observation that the VBM filter
  removed nothing (68 → 68) was a property of this dataset, not a theorem, and the
  README no longer claims otherwise.
- **Float equality.** Used `nunique() == 1` to check active-learning seed pools were
  shared. The pools were shared; two identical computations differed in the last
  bit. Compare with a tolerance.

## 8. Verify in the target environment, not a convenient one

The host runs Python 3.12; the owner's Mac runs 3.9.6. Rather than syntax-checking
for 3.9 compatibility, a real CPython 3.9.25 was installed via `uv` and the entire
pipeline, notebook and test suite executed there. This surfaced the genuine pinning
constraints (numpy < 2.1, scipy < 1.14, pymatgen ≤ 2024.8.9 are the last 3.9-supporting
releases) that a syntax check would have missed entirely.

## 9. Validate physics code against values you can look up

Every descriptor was checked against an independent source before use: SrTiO₃'s
Goldschmidt factor against the textbook 1.00; BaTiO₃ > 1 and CaTiO₃ < 1 against
their known tetragonal/orthorhombic distortions; oxidation states against
charge balance; and the whole band-edge convention against five experimentally
established photocatalysts. The last of these is what gives confidence that the
shortlist means something — it recovers the oxynitride family without ever being
told about it.
