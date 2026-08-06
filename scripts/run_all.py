#!/usr/bin/env python
"""Reproduce every figure and every number quoted in the README, from scratch.

    python scripts/run_all.py            # full run
    python scripts/run_all.py --quick    # smaller active-learning experiment

Outputs
-------
figures/   committed PNGs
results/   CSV/JSON tables, including results/summary.json which is the single
           source of truth for every number in the README.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from perovskite_ml import config  # noqa: E402
from perovskite_ml import active_learning as al  # noqa: E402
from perovskite_ml import data as dataio  # noqa: E402
from perovskite_ml import features as feat  # noqa: E402
from perovskite_ml import models as mdl  # noqa: E402
from perovskite_ml import plotting as viz  # noqa: E402
from perovskite_ml import screening as scr  # noqa: E402
from perovskite_ml import uncertainty as unc  # noqa: E402


def log(msg: str) -> None:
    print("[{}] {}".format(time.strftime("%H:%M:%S"), msg), flush=True)


def jsonable(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, dict):
        return {k: jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    return obj


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="smaller AL experiment")
    parser.add_argument("--n-jobs", type=int, default=8)
    args = parser.parse_args()

    summary = {}
    t0 = time.time()

    # ---------------------------------------------------------------- data
    log("loading dataset (downloads to DataCache/ on first run)")
    df = dataio.load_processed()
    summary["dataset"] = dataio.summarise(df)
    summary["dataset"]["name"] = config.DATASET_NAME
    log("  {:,} materials, {:,} semiconducting".format(
        summary["dataset"]["n_total"], summary["dataset"]["n_gapped"]))

    # Cross-check the two possible A/B site conventions and record the rate.
    raw = dataio.load_raw()
    agree = 0
    for formula, struct in zip(raw["formula"], raw["structure"]):
        f_a, f_b, _ = dataio.parse_formula(formula)
        g_a, g_b, _ = dataio.assign_ab_sites(struct)
        agree += int((f_a, f_b) == (g_a, g_b))
    summary["dataset"]["site_assignment_agreement"] = agree / len(raw)
    log("  formula-order vs geometry site agreement: {:.2%}".format(agree / len(raw)))

    # --------------------------------------------------- site-blind floor
    # The irreducible RMSE any composition-only (site-blind) model must pay,
    # because this dataset contains A/B-swapped pairs with different targets.
    key = [
        "_".join(sorted([a, b])) + "|{:.3f}_{:.3f}_{:.3f}_{:.3f}".format(o, n, f, s)
        for a, b, o, n, f, s in zip(
            df.A_site, df.B_site, df.frac_O, df.frac_N, df.frac_F, df.frac_S
        )
    ]
    tmp = pd.DataFrame({"key": key, "gap": df["gap gllbsc"].values})
    grp = tmp.groupby("key")["gap"].agg(["min", "max", "size"])
    pairs = grp[grp["size"] == 2]
    delta = (pairs["max"] - pairs["min"]).values
    floor = float(np.sqrt(np.sum((delta / 2.0) ** 2) * 2 / len(df)))
    summary["site_blind_floor"] = {
        "n_swapped_pairs": int(len(pairs)),
        "n_rows_in_pairs": int(2 * len(pairs)),
        "n_pairs_differing": int((delta > 0).sum()),
        "n_pairs_differing_gt_1eV": int((delta > 1).sum()),
        "max_pair_gap_difference_eV": float(delta.max()),
        "irreducible_rmse_eV": floor,
    }
    log("  site-blind irreducible RMSE floor: {:.4f} eV".format(floor))

    # ------------------------------------------------------------ features
    log("building features")
    x, groups = feat.feature_matrix(df, n_jobs=args.n_jobs)
    phys = feat.build_physical_features(df)
    summary["features"] = {
        "n_total": int(x.shape[1]),
        "groups": {k: len(v) for k, v in groups.items()},
        "charge_balanced_fraction": float(phys["charge_balanced"].mean()),
        "shannon_exact_A_fraction": float((phys["radii_tier_A"] == 0).mean()),
        "shannon_exact_B_fraction": float((phys["radii_tier_B"] == 0).mean()),
        "physical_feature_names": groups["physical"],
    }

    # Charge balance vs metallicity -- a pure electron-counting result.
    bal = phys["charge_balanced"].astype(bool).values
    metal = df["is_metal"].values
    p_bal = float((~metal[bal]).mean())
    p_unbal = float((~metal[~bal]).mean())
    summary["charge_balance_effect"] = {
        "p_semiconducting_if_balanced": p_bal,
        "p_semiconducting_if_unbalanced": p_unbal,
        "enrichment": p_bal / p_unbal if p_unbal > 0 else float("nan"),
    }
    log("  charge-balanced -> P(gap>0)={:.4f} vs {:.4f} ({:.1f}x)".format(
        p_bal, p_unbal, summary["charge_balance_effect"]["enrichment"]))

    y = df["gap gllbsc"].values
    is_metal = df["is_metal"].values

    # ------------------------------------------------------------ ablation
    log("feature ablation (regression)")
    ablation = mdl.evaluate_regressors(x, y, is_metal, groups)
    ablation.to_csv(os.path.join(config.RESULTS, "ablation_regression.csv"), index=False)
    best = ablation.sort_values("gapped_mae").iloc[0]
    summary["best_regressor"] = jsonable(best.to_dict())
    log("  best: {} on {} -> gapped MAE {:.3f} eV, gapped R2 {:.3f}".format(
        best["model"], best["feature_set"], best["gapped_mae"], best["gapped_r2"]))

    log("feature ablation (metal/non-metal classification)")
    clf = mdl.evaluate_classifiers(x, (~is_metal).astype(int), groups)
    clf.to_csv(os.path.join(config.RESULTS, "ablation_classification.csv"), index=False)
    best_clf = clf.sort_values("pr_auc", ascending=False).iloc[0]
    summary["best_classifier"] = jsonable(best_clf.to_dict())
    log("  best: {} on {} -> PR-AUC {:.3f} (lift {:.1f}x), ROC-AUC {:.3f}".format(
        best_clf["model"], best_clf["feature_set"], best_clf["pr_auc"],
        best_clf["pr_auc_lift"], best_clf["roc_auc"]))

    # ------------------------------------------------------------------ CV
    log("cross-validation on the training partition only")
    cv = mdl.cross_validate_regressor(
        x, y, is_metal, str(best["model"]), groups[str(best["feature_set"])]
    )
    cv.to_csv(os.path.join(config.RESULTS, "cv_best_model.csv"), index=False)
    summary["cv"] = {
        "model": str(best["model"]),
        "feature_set": str(best["feature_set"]),
        "folds": int(len(cv)),
        "all_rmse_mean": float(cv["all_rmse"].mean()),
        "all_rmse_std": float(cv["all_rmse"].std()),
        "gapped_mae_mean": float(cv["gapped_mae"].mean()),
        "gapped_mae_std": float(cv["gapped_mae"].std()),
        "gapped_r2_mean": float(cv["gapped_r2"].mean()),
        "gapped_r2_std": float(cv["gapped_r2"].std()),
    }
    log("  CV gapped MAE {:.3f} +/- {:.3f} eV".format(
        summary["cv"]["gapped_mae_mean"], summary["cv"]["gapped_mae_std"]))

    # ------------------------------------------------- final fit + parity
    best_cols = groups[str(best["feature_set"])]
    train_idx, test_idx = mdl.split_indices(len(x), stratify=is_metal)
    final = mdl.make_regressor(str(best["model"]))
    final.fit(x.iloc[train_idx][best_cols], y[train_idx])
    pred_test = final.predict(x.iloc[test_idx][best_cols])
    summary["final_test"] = mdl.stratified_regression_metrics(
        y[test_idx], pred_test, is_metal[test_idx]
    )
    viz.plot_parity(
        y[test_idx], pred_test, is_metal[test_idx],
        "Band-gap prediction: {} on '{}' features".format(best["model"], best["feature_set"]),
    )

    # --------------------------------------------- surrogate screening use
    # The single held-out split contains only a couple of true candidates, far
    # too few for a meaningful precision/recall estimate. Use out-of-fold
    # predictions over the whole space instead: every material is predicted by
    # a model that never saw its label, so all candidates can be evaluated.
    log("out-of-fold predictions over the full space (for surrogate screening)")
    oof = mdl.out_of_fold_predictions(x, y, is_metal, str(best["model"]), best_cols)
    np.save(os.path.join(config.RESULTS, "oof_gap_predictions.npy"), oof)
    summary["oof_metrics"] = mdl.stratified_regression_metrics(y, oof, is_metal)

    summary["surrogate_screening_holdout"] = scr.surrogate_screening_performance(
        df.reset_index(drop=True), pred_test, test_idx
    )
    summary["surrogate_screening_oof"] = scr.surrogate_screening_performance(
        df.reset_index(drop=True), oof, np.arange(len(df))
    )
    s_oof = summary["surrogate_screening_oof"]
    log("  out-of-fold screening: precision {:.2f}, recall {:.2f} "
        "({} true candidates, {} predicted)".format(
            s_oof["precision"], s_oof["recall"],
            s_oof["n_true_candidates"], s_oof["n_predicted_candidates"]))

    # -------------------------------------------------------- importances
    log("permutation importance (held-out test set)")
    rf = mdl.make_regressor("random_forest")
    rf.fit(x.iloc[train_idx][best_cols], y[train_idx])
    imp = mdl.permutation_importance_df(
        rf, x.iloc[test_idx][best_cols], y[test_idx], n_repeats=5
    )
    imp.to_csv(os.path.join(config.RESULTS, "permutation_importance.csv"), index=False)

    # Group-level importance: the honest measure when features are correlated.
    group_imp = mdl.group_permutation_importance(
        rf, x.iloc[test_idx][best_cols], y[test_idx],
        {k: v for k, v in groups.items() if k in ("magpie", "site_resolved", "physical")},
    )
    group_imp.to_csv(os.path.join(config.RESULTS, "group_importance.csv"), index=False)

    top20 = imp.head(20)["feature"].tolist()
    summary["importance"] = {
        "top20": top20,
        "n_physical_in_top20": int(sum(1 for f in top20 if f in set(groups["physical"]))),
        "top10": imp.head(10)[["feature", "importance_mean"]].to_dict("records"),
        "by_group": jsonable(group_imp.to_dict("records")),
    }
    for _, r in group_imp.iterrows():
        log("  group {:<14} ({:3d} features) -> MAE +{:.4f} eV when permuted".format(
            r["group"], int(r["n_features"]), r["importance_mean"]))
    viz.plot_feature_importance(imp, groups["physical"])

    # -------------------------------------------------------- uncertainty
    log("uncertainty quantification")
    rf_mean, rf_std = unc.forest_prediction_with_std(rf, x.iloc[test_idx][best_cols])
    calib = unc.calibration_table(y[test_idx], rf_mean, rf_std)
    calib.to_csv(os.path.join(config.RESULTS, "uncertainty_calibration.csv"), index=False)
    cov = unc.gaussian_interval_coverage(y[test_idx], rf_mean, rf_std)

    # Quantile regression on the FULL space -- expected to degenerate, and
    # measured rather than assumed (see uncertainty.py for why).
    qmodels_full = unc.fit_quantile_models(x.iloc[train_idx][best_cols], y[train_idx])
    qpred_full = unc.quantile_predictions(qmodels_full, x.iloc[test_idx][best_cols])
    degen = unc.detect_degenerate_interval(qpred_full[0.05], qpred_full[0.95])
    qcov_full = unc.interval_coverage(y[test_idx], qpred_full[0.05], qpred_full[0.95])
    gapped_test = ~is_metal[test_idx]
    qcov_full_gapped = unc.interval_coverage(
        y[test_idx][gapped_test],
        qpred_full[0.05][gapped_test],
        qpred_full[0.95][gapped_test],
    )
    log("  quantile on full space: {:.0%} of intervals have zero width "
        "(coverage on semiconductors {:.1%})".format(
            degen["fraction_zero_width"], qcov_full_gapped["coverage"]))

    # The meaningful conditional question: given a gap exists, how uncertain?
    gapped_all = ~is_metal
    g_idx = np.where(gapped_all)[0]
    g_train = np.array([i for i in g_idx if i in set(train_idx.tolist())])
    g_test = np.array([i for i in g_idx if i in set(test_idx.tolist())])
    qmodels_g = unc.fit_quantile_models(x.iloc[g_train][best_cols], y[g_train])
    qpred_g = unc.quantile_predictions(qmodels_g, x.iloc[g_test][best_cols])
    qcov_g = unc.interval_coverage(y[g_test], qpred_g[0.05], qpred_g[0.95])
    log("  quantile on semiconductors only: coverage {:.1%}, mean width {:.2f} eV".format(
        qcov_g["coverage"], qcov_g["mean_width"]))

    summary["uncertainty"] = {
        "ensemble_90pct_coverage": cov["coverage"],
        "ensemble_mean_interval_width_eV": cov["mean_width"],
        "ensemble_nominal": 0.90,
        "mean_overconfidence_ratio": float(calib["overconfidence_ratio"].mean()),
        "corr_std_vs_abserr": float(
            np.corrcoef(rf_std, np.abs(y[test_idx] - rf_mean))[0, 1]
        ),
        "quantile_fullspace_degenerate": degen,
        "quantile_fullspace_coverage_all": qcov_full["coverage"],
        "quantile_fullspace_coverage_gapped": qcov_full_gapped["coverage"],
        "quantile_gapped_only_coverage": qcov_g["coverage"],
        "quantile_gapped_only_mean_width_eV": qcov_g["mean_width"],
        "quantile_gapped_only_n": qcov_g["n"],
    }
    log("  ensemble 90% interval coverage {:.1%} (nominal 90%)".format(cov["coverage"]))
    viz.plot_uncertainty(calib, y[test_idx], rf_mean, rf_std, cov, qcov_g)

    # ---------------------------------------------------- active learning
    log("active-learning experiment")
    solar_window = (
        (df["gap gllbsc"] >= config.GAP_MIN_EV) & (df["gap gllbsc"] <= config.GAP_MAX_EV)
    ).values
    n_seeds = 2 if args.quick else config.AL_N_SEEDS
    n_rounds = 6 if args.quick else config.AL_ROUNDS
    pool = 3000 if args.quick else config.AL_POOL_SIZE

    curves = al.run_experiment(
        x[best_cols], y, solar_window,
        n_seeds=n_seeds, n_rounds=n_rounds, pool_size=pool,
    )
    curves.to_csv(os.path.join(config.RESULTS, "active_learning_curves.csv"), index=False)
    al_summary = al.summarise_experiment(curves)
    al_summary.to_csv(os.path.join(config.RESULTS, "active_learning_summary.csv"), index=False)
    al_final = al.compare_final(curves)
    al_final.to_csv(os.path.join(config.RESULTS, "active_learning_final.csv"), index=False)

    summary["active_learning"] = {
        "n_seeds": int(n_seeds),
        "n_rounds": int(n_rounds),
        "pool_size": int(pool),
        "seed_size": int(config.AL_SEED_SIZE),
        "batch_size": int(config.AL_BATCH_SIZE),
        "target": "gap in [{:.1f}, {:.1f}] eV".format(config.GAP_MIN_EV, config.GAP_MAX_EV),
        "n_targets_in_full_space": int(solar_window.sum()),
        "final": jsonable(al_final.to_dict("records")),
    }
    for _, r in al_final.iterrows():
        log("  {:<12} final RMSE {:.4f}  delta vs random {:+.4f}  wins {}/{}".format(
            r["strategy"], r["final_rmse_mean"], r["rmse_delta_vs_random_mean"],
            r["rmse_wins_vs_random"], r["n_seeds"]))
    viz.plot_active_learning(
        al_summary, "gap in {:.1f}-{:.1f} eV window".format(config.GAP_MIN_EV, config.GAP_MAX_EV)
    )

    # ------------------------------------------------------------ screening
    log("screening the full space against the water-splitting criteria")
    funnel = scr.screening_funnel(df)
    funnel.to_csv(os.path.join(config.RESULTS, "screening_funnel.csv"), index=False)

    shortlist = scr.annotate_known(scr.rank_candidates(df))
    cols = [
        "rank", "formula", "gap gllbsc", "cbm_nhe", "vbm_nhe", "e_form",
        "headroom_h2_v", "headroom_o2_v", "min_headroom_v", "A_site", "B_site",
        "known_photocatalyst", "literature_note",
    ]
    shortlist[cols].to_csv(os.path.join(config.RESULTS, "shortlist.csv"), index=False)

    strict = scr.annotate_known(
        scr.rank_candidates(df, margin=config.OVERPOTENTIAL_MARGIN_V)
    )
    strict[cols].to_csv(os.path.join(config.RESULTS, "shortlist_strict.csv"), index=False)

    lit = scr.literature_recovery(df)
    lit.to_csv(os.path.join(config.RESULTS, "literature_recovery.csv"), index=False)

    summary["screening"] = {
        "funnel": jsonable(funnel.to_dict("records")),
        "n_shortlist": int(len(shortlist)),
        "n_shortlist_strict_margin": int(len(strict)),
        "n_known_in_shortlist": int(shortlist["known_photocatalyst"].sum()),
        "known_in_shortlist": shortlist[shortlist["known_photocatalyst"]]["formula"].tolist(),
        "shortlist": jsonable(shortlist[cols].to_dict("records")),
        "n_literature_in_dataset": int(lit["in_dataset"].sum()),
        "n_literature_straddling": int(lit["straddles"].sum()),
        "n_literature_passing": int(lit["passes_all"].sum()),
    }
    log("  shortlist: {} candidates, {} of them experimentally known".format(
        len(shortlist), int(shortlist["known_photocatalyst"].sum())))

    # -------------------------------------------------------------- figures
    log("rendering figures")
    viz.plot_dataset_overview(df)
    viz.plot_band_edge_map(df, shortlist)
    viz.plot_tolerance_factor(df, phys)
    viz.plot_feature_ablation(ablation)
    viz.plot_screening_funnel(funnel)
    viz.plot_shortlist_levels(shortlist)

    summary["runtime_seconds"] = time.time() - t0
    summary["versions"] = {}
    for mod in ("numpy", "pandas", "sklearn", "matminer", "matplotlib"):
        try:
            summary["versions"][mod] = __import__(mod).__version__
        except Exception:
            summary["versions"][mod] = "unknown"
    summary["python"] = sys.version.split()[0]

    with open(os.path.join(config.RESULTS, "summary.json"), "w") as fh:
        json.dump(jsonable(summary), fh, indent=2)

    log("done in {:.0f}s -- results/summary.json written".format(summary["runtime_seconds"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
