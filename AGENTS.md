# AGENTS.md

Operating notes for anyone — human or agent — working in this repository.

## Scope

Machine-learning screening of cubic ABX₃ perovskites as photocatalysts for water
splitting, built on the public Castelli *et al.* (2012) GLLB-SC dataset
(18,928 compositions).

**In scope**
- Feature engineering from composition and perovskite crystal chemistry.
- Band-gap regression, metal/semiconductor classification, uncertainty
  quantification, active-learning acquisition studies.
- Screening against band-gap and band-edge-straddling criteria; candidate ranking.

**Out of scope — do not add without discussion**
- Any new first-principles calculation. This project consumes published DFT; it
  does not produce it. Claiming otherwise would misrepresent the work.
- Structure-based (as opposed to composition-based) featurisation. The dataset's
  structures are idealised cubic cells, so structural descriptors would encode
  the idealisation rather than real crystallography.
- Experimental claims. Nothing here has been synthesised or measured.

## Commands

```bash
make setup      # create .venv, install pinned deps
make test       # pytest, ~5 s, no network needed beyond a cached dataset
make run        # full pipeline: ~9 min, writes figures/ and results/
make run-quick  # same but a smaller active-learning experiment (~4 min)
make notebook   # rebuild + execute the narrative notebook
```

Anything invoking the package needs `src` on the path; the Makefile sets
`PYTHONPATH=src` for you. Scripts and `tests/conftest.py` bootstrap it themselves,
so there is no install step to forget.

## Validation

Run `make test` before and after any change. 81 tests, none of them placeholders:

- `tests/test_physics.py` — tolerance factors against hand calculations and
  textbook values (SrTiO₃ *t* = 1.0016), Bartel τ against its published
  definition, charge-balance assignment, Butler–Ginley geometric mean.
- `tests/test_screening.py` — every screening criterion probed *exactly* at its
  threshold and either side; explicit test that the band-edge sign convention is
  not inverted; ranking and funnel invariants.
- `tests/test_no_leakage.py` — train/test disjointness, structural assertion that
  no transformer is ever fitted outside a `Pipeline`, a spy that records every
  index CV trains on and asserts it never touches the test partition, and a check
  that the active-learning test set is not acquirable.
- `tests/test_data_integrity.py` — asserts the load-bearing dataset facts
  (`vbm − cbm == gap`, 0.1 eV quantisation) and that known photocatalysts land
  where the experimental literature says.

Tests that need the dataset skip cleanly if it has not been downloaded, so the
pure-logic tests still run offline.

**After changing anything numerical, re-run `make run` and re-check the README.**
Every number in the README comes from `results/summary.json`; they must agree.

## Data handling

- Raw data downloads to `DataCache/` on first use and is **git-ignored**. Never
  commit it.
- `results/` holds small derived CSV/JSON and **is** committed, so the README is
  verifiable without a re-run. `results/*.npy` is ignored (regenerable).
- No credentials, API keys, or personal data are involved anywhere in this
  project. Do not introduce any.
- The dataset is public and citable. Keep the citation intact in `README.md`,
  `src/perovskite_ml/data.py`, and the notebook.

## Continuity

Things that were established the hard way and should not be silently undone:

1. **A/B site assignment comes from the `formula` string, not the geometry.**
   The dataset contains both orderings of each cation pair as separate
   calculations. The two conventions agree for 97.3% of entries; the
   disagreements are chemically inverted cells whose relaxed geometry no longer
   defines an A site. Using geometry collapses swapped pairs onto identical
   features — losing information *and* creating a leakage path. See the docstring
   of `data.parse_formula`.

2. **Band edges are absolute (below vacuum), so `vbm − cbm == gap`.** Verified to
   ~10⁻¹⁵ eV. NHE conversion subtracts 4.44 V. Inverting this silently produces a
   plausible-looking but wrong shortlist; `test_straddling_sign_convention_is_not_inverted`
   guards it.

3. **Report regression metrics stratified.** 96.1% of the target is exactly zero,
   so a global R² is close to meaningless on its own. Always report the
   semiconductor subset alongside.

4. **Quantile regression degenerates on the full space** (both quantiles predict
   0, zero-width intervals). This is arithmetic, not a bug — see
   `uncertainty.py`. Fit it on the gapped subset instead.

5. **`charge_balanced` is a legitimate feature; `radii_tier_*` are not.** The
   former is physics (electron counting, 7× enrichment). The latter describe how
   complete Shannon's tables happened to be and are excluded from every model.

6. **Honest reporting is the point.** The README states where the hand-derived
   features *lose* (absolute group permutation importance) as well as where they
   win. Do not remove the counter-evidence to make the result look cleaner.

## Style

- Python 3.9 compatible: no PEP 604 (`X | Y`) unions at runtime, no `match`, no
  3.10+ stdlib. `from __future__ import annotations` is used throughout.
- Constants live in `src/perovskite_ml/config.py` with a citation or a
  justification. Do not hard-code a threshold anywhere else.
