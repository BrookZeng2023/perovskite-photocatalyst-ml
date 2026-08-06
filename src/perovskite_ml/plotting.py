"""Figures. Every plot here is produced from a real run; none are illustrative."""
from __future__ import annotations

import os
from typing import Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from . import config

plt.rcParams.update(
    {
        "figure.dpi": 130,
        "savefig.dpi": 150,
        "savefig.bbox": "tight",
        "font.size": 9,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.axisbelow": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
    }
)

C_METAL = "#9aa5b1"
C_GAP = "#2f6f9f"
C_CAND = "#d1495b"
C_ACC = "#00798c"
C_WARN = "#edae49"


def _save(fig: plt.Figure, name: str) -> str:
    path = os.path.join(config.FIGURES, name)
    fig.savefig(path)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------
def plot_dataset_overview(df: pd.DataFrame) -> str:
    """Target distributions and the zero-inflation that dominates this dataset."""
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 6.4))
    gap = df["gap gllbsc"]

    ax = axes[0, 0]
    n_metal = int((gap <= 0).sum())
    n_gapped = int((gap > 0).sum())
    ax.bar(
        ["metallic\n(gap = 0)", "semiconducting\n(gap > 0)"],
        [n_metal, n_gapped],
        color=[C_METAL, C_GAP],
    )
    for i, v in enumerate([n_metal, n_gapped]):
        ax.text(i, v, "{:,}\n{:.1f}%".format(v, 100 * v / len(df)), ha="center", va="bottom")
    ax.set_ylabel("count")
    ax.set_title("(a) 96% of the space is metallic", loc="left", fontweight="bold")
    ax.set_ylim(0, n_metal * 1.25)

    ax = axes[0, 1]
    ax.hist(gap[gap > 0], bins=40, color=C_GAP)
    ax.axvspan(config.GAP_MIN_EV, config.GAP_MAX_EV, color=C_CAND, alpha=0.18)
    ax.axvline(1.23, color="k", ls="--", lw=1)
    ax.text(1.26, ax.get_ylim()[1] * 0.88, "1.23 eV\nH$_2$O minimum", fontsize=7)
    ax.set_xlabel("GLLB-SC band gap (eV)")
    ax.set_ylabel("count")
    ax.set_title(
        "(b) Gap distribution of the {:,} semiconductors".format(n_gapped),
        loc="left",
        fontweight="bold",
    )

    ax = axes[1, 0]
    ax.hist(df["e_form"], bins=50, color=C_ACC)
    ax.axvline(
        config.E_FORM_MAX_EV_PER_ATOM, color=C_CAND, ls="--", lw=1.2,
        label="stability cut ({:.2f})".format(config.E_FORM_MAX_EV_PER_ATOM),
    )
    ax.set_xlabel("heat of formation (eV/atom)")
    ax.set_ylabel("count")
    ax.legend(fontsize=7)
    ax.set_title("(c) Stability proxy", loc="left", fontweight="bold")

    ax = axes[1, 1]
    counts = [int((df["frac_" + a] > 0).sum()) for a in config.ANIONS]
    ax.bar(list(config.ANIONS), counts, color=C_ACC)
    ax.set_ylabel("compounds containing anion")
    ax.set_title("(d) Anion sublattice composition", loc="left", fontweight="bold")

    fig.suptitle(
        "Castelli cubic perovskites: {:,} compositions".format(len(df)),
        fontweight="bold",
    )
    fig.tight_layout()
    return _save(fig, "fig01_dataset_overview.png")


# --------------------------------------------------------------------------
def _stagger_labels(values, min_sep):
    """Greedy 1-D de-overlap: nudge sorted positions apart by at least min_sep.

    Returns positions in the *original* order of ``values``.
    """
    order = np.argsort(values)
    placed = np.array(values, dtype=float)[order].copy()
    for i in range(1, len(placed)):
        if placed[i] - placed[i - 1] < min_sep:
            placed[i] = placed[i - 1] + min_sep
    out = np.empty_like(placed)
    out[order] = placed
    return out


def plot_band_edge_map(df: pd.DataFrame, shortlist: pd.DataFrame) -> str:
    """The decisive physics figure: band edges against the water redox levels.

    Two panels: the whole space, then a zoom on the screening window where the
    candidates live, so the shortlist can actually be read.
    """
    gapped = df[df["gap gllbsc"] > 0]
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.6), gridspec_kw={"width_ratios": [1.35, 1]})

    for ax in axes:
        ax.scatter(
            gapped["gap gllbsc"], gapped["cbm_nhe"], s=8, c="#6b8fa8", alpha=0.5,
            label="CBM (all semiconductors)", edgecolors="none",
        )
        ax.scatter(
            gapped["gap gllbsc"], gapped["vbm_nhe"], s=8, c="#c9b48a", alpha=0.5,
            label="VBM (all semiconductors)", edgecolors="none",
        )
        ax.axhline(config.E_H2, color=C_ACC, lw=1.7, zorder=4)
        ax.axhline(config.E_O2, color=C_CAND, lw=1.7, zorder=4)
        ax.axvspan(config.GAP_MIN_EV, config.GAP_MAX_EV, color=C_CAND, alpha=0.07)
        if len(shortlist):
            ax.vlines(
                shortlist["gap gllbsc"], shortlist["cbm_nhe"], shortlist["vbm_nhe"],
                color=C_CAND, lw=1.5, alpha=0.9, zorder=5,
            )
            for col in ("cbm_nhe", "vbm_nhe"):
                ax.scatter(
                    shortlist["gap gllbsc"], shortlist[col], s=32, c=C_CAND,
                    zorder=6, edgecolors="white", linewidths=0.6,
                )
        ax.invert_yaxis()  # electrochemical convention: more positive = downward
        ax.set_xlabel("GLLB-SC band gap (eV)")

    # ---- panel (a): the whole space
    ax = axes[0]
    ax.set_xlim(0, 7.4)
    ax.set_ylabel("band edge (V vs NHE, pH 0)")
    ax.text(0.12, config.E_H2 - 0.14, "H$^+$/H$_2$  (0.00 V)", fontsize=8,
            color=C_ACC, va="bottom", fontweight="bold")
    ax.text(0.12, config.E_O2 + 0.30, "O$_2$/H$_2$O  (1.23 V)", fontsize=8,
            color=C_CAND, va="top", fontweight="bold")
    ax.set_title("(a) All {:,} semiconductors".format(len(gapped)), loc="left", fontweight="bold")
    handles, labels = ax.get_legend_handles_labels()
    handles.append(Line2D([0], [0], color=C_CAND, lw=1.6, marker="o", markersize=5))
    labels.append("shortlisted (n={})".format(len(shortlist)))
    ax.legend(handles[:2] + handles[2:], labels[:2] + labels[2:], loc="lower right", fontsize=7.6)

    # ---- panel (b): zoom on the screening window, with readable labels
    ax = axes[1]
    ax.set_xlim(config.GAP_MIN_EV - 0.35, config.GAP_MAX_EV + 0.85)
    if len(shortlist):
        lo = float(shortlist["cbm_nhe"].min()) - 0.5
        hi = float(shortlist["vbm_nhe"].max()) + 0.35
        ax.set_ylim(hi, lo)  # inverted
        ys = _stagger_labels(shortlist["cbm_nhe"].values, 0.145)
        for (_, r), y in zip(shortlist.iterrows(), ys):
            ax.annotate(
                r["formula"],
                xy=(r["gap gllbsc"], r["cbm_nhe"]),
                xytext=(config.GAP_MAX_EV + 0.30, y),
                fontsize=7.4, color="#7a1f2b", fontweight="bold",
                va="center", ha="left",
                arrowprops=dict(arrowstyle="-", color="#b98b93", lw=0.6,
                                shrinkA=0, shrinkB=2),
            )
    ax.text(config.GAP_MIN_EV - 0.28, config.E_H2 - 0.06, "H$^+$/H$_2$", fontsize=7.6,
            color=C_ACC, va="bottom", fontweight="bold")
    ax.text(config.GAP_MIN_EV - 0.28, config.E_O2 + 0.10, "O$_2$/H$_2$O", fontsize=7.6,
            color=C_CAND, va="top", fontweight="bold")
    ax.set_title("(b) Zoom: the screening window", loc="left", fontweight="bold")

    fig.suptitle(
        "Band-edge straddling of the water redox window: "
        "a candidate needs CBM above 0 V and VBM below 1.23 V",
        fontweight="bold",
    )
    fig.tight_layout()
    return _save(fig, "fig02_band_edge_map.png")


# --------------------------------------------------------------------------
def plot_tolerance_factor(df: pd.DataFrame, phys: pd.DataFrame) -> str:
    """Goldschmidt-octahedral structure map, coloured by electronic character."""
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.3))

    gap = df["gap gllbsc"].values
    t = phys["goldschmidt_t"].values
    mu = phys["octahedral_factor"].values
    metal = gap <= 0

    ax = axes[0]
    ax.scatter(t[metal], mu[metal], s=4, c=C_METAL, alpha=0.3, edgecolors="none", label="metallic")
    sc = ax.scatter(
        t[~metal], mu[~metal], s=12, c=gap[~metal], cmap="viridis",
        alpha=0.95, edgecolors="none", label="semiconducting",
    )
    ax.axvline(config.GOLDSCHMIDT_MIN, color="k", ls=":", lw=1)
    ax.axvline(config.GOLDSCHMIDT_MAX, color="k", ls=":", lw=1)
    ax.axhline(0.414, color="k", ls="--", lw=1)
    ax.text(1.58, 0.404, "octahedral limit 0.414", fontsize=7, va="top", ha="right")
    ax.text(
        0.5 * (config.GOLDSCHMIDT_MIN + config.GOLDSCHMIDT_MAX), 1.30,
        "perovskite-stable\nwindow", fontsize=6.8, ha="center", va="top", color="#444",
    )
    ax.set_xlabel("Goldschmidt tolerance factor $t$")
    ax.set_ylabel("octahedral factor $\\mu = r_B/r_X$")
    ax.set_xlim(0.5, 1.6)
    fig.colorbar(sc, ax=ax, label="band gap (eV)")
    ax.set_title("(a) Structure map", loc="left", fontweight="bold")
    ax.legend(fontsize=7, loc="upper right")

    ax = axes[1]
    bins = np.linspace(0.5, 1.6, 23)
    idx = np.digitize(t, bins)
    xs, ys, ns = [], [], []
    for b in range(1, len(bins)):
        m = idx == b
        if m.sum() >= 30:
            xs.append(0.5 * (bins[b - 1] + bins[b]))
            ys.append(100 * float((gap[m] > 0).mean()))
            ns.append(int(m.sum()))
    ax.bar(xs, ys, width=0.045, color=C_GAP)
    ax.axvspan(config.GOLDSCHMIDT_MIN, config.GOLDSCHMIDT_MAX, color=C_CAND, alpha=0.12)
    ax.set_xlabel("Goldschmidt tolerance factor $t$")
    ax.set_ylabel("% semiconducting")
    ax.set_title(
        "(b) Gap opening peaks in the perovskite-stable window",
        loc="left", fontweight="bold",
    )
    fig.tight_layout()
    return _save(fig, "fig03_tolerance_factor.png")


# --------------------------------------------------------------------------
def plot_feature_ablation(results: pd.DataFrame) -> str:
    """The central experiment: which feature family actually carries signal."""
    order = ["magpie", "site_resolved", "physical", "magpie+physical", "site+physical", "all"]
    present = [o for o in order if o in set(results["feature_set"])]
    models = [m for m in ["ridge", "random_forest", "gradient_boosting"] if m in set(results["model"])]

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4))
    width = 0.8 / max(len(models), 1)
    xs = np.arange(len(present))
    colors = {"ridge": C_METAL, "random_forest": C_ACC, "gradient_boosting": C_GAP}

    dummy = results[results.model == "dummy"]

    for metric, ax, title in [
        ("all_rmse", axes[0], "(a) RMSE over the full space (lower better)"),
        ("gapped_mae", axes[1], "(b) MAE on semiconductors only (lower better)"),
    ]:
        for j, m in enumerate(models):
            vals = [
                float(results[(results.feature_set == f) & (results.model == m)][metric].iloc[0])
                for f in present
            ]
            ax.bar(xs + j * width, vals, width=width, label=m.replace("_", " "), color=colors.get(m))
        ax.set_xticks(xs + width * (len(models) - 1) / 2)
        ax.set_xticklabels([p.replace("+", "\n+") for p in present], fontsize=7.5)
        ax.set_title(title, loc="left", fontweight="bold")

        # Reference lines go in the legend, never as inline text: with six
        # feature sets there is no reliable empty region to annotate into.
        handles, labels = ax.get_legend_handles_labels()
        if len(dummy):
            base = float(dummy[metric].iloc[0])
            ax.axhline(base, color="#666", ls=":", lw=1.3)
            handles.append(Line2D([0], [0], color="#666", ls=":", lw=1.3))
            labels.append("predict-the-mean baseline")
        if metric == "all_rmse":
            ax.axhline(0.308, color=C_CAND, ls="--", lw=1.4)
            handles.append(Line2D([0], [0], color=C_CAND, ls="--", lw=1.4))
            labels.append("site-blind floor (0.308 eV)")
        ax.legend(handles, labels, fontsize=7.2, loc="upper right", ncol=1)

    axes[0].set_ylabel("RMSE (eV)")
    axes[1].set_ylabel("MAE (eV)")
    axes[0].set_ylim(0, max(0.62, float(results["all_rmse"].max()) * 1.24))
    axes[1].set_ylim(0, float(results["gapped_mae"].max()) * 1.26)
    fig.suptitle(
        "Feature-family ablation for band-gap prediction", fontweight="bold",
    )
    fig.tight_layout()
    return _save(fig, "fig04_feature_ablation.png")


# --------------------------------------------------------------------------
def plot_parity(
    y_true: np.ndarray, y_pred: np.ndarray, is_metal: np.ndarray, title: str
) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.4))
    is_metal = np.asarray(is_metal, dtype=bool)

    ax = axes[0]
    ax.scatter(y_true[is_metal], y_pred[is_metal], s=6, c=C_METAL, alpha=0.4,
               edgecolors="none", label="metallic (true gap 0)")
    ax.scatter(y_true[~is_metal], y_pred[~is_metal], s=14, c=C_GAP, alpha=0.75,
               edgecolors="none", label="semiconducting")
    lim = [-0.2, max(float(np.max(y_true)), float(np.max(y_pred))) + 0.3]
    ax.plot(lim, lim, "k--", lw=1)
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("DFT (GLLB-SC) gap (eV)")
    ax.set_ylabel("predicted gap (eV)")
    ax.legend(fontsize=7.5, loc="upper left")
    ax.set_title("(a) All test materials", loc="left", fontweight="bold")

    ax = axes[1]
    ax.scatter(y_true[~is_metal], y_pred[~is_metal], s=18, c=C_GAP, alpha=0.8, edgecolors="none")
    lim2 = [0, max(float(np.max(y_true[~is_metal])), float(np.max(y_pred[~is_metal]))) + 0.3]
    ax.plot(lim2, lim2, "k--", lw=1)
    ax.axvspan(config.GAP_MIN_EV, config.GAP_MAX_EV, color=C_CAND, alpha=0.10)
    ax.axhspan(config.GAP_MIN_EV, config.GAP_MAX_EV, color=C_CAND, alpha=0.10)
    ax.set_xlim(lim2); ax.set_ylim(lim2)
    ax.set_xlabel("DFT (GLLB-SC) gap (eV)")
    ax.set_ylabel("predicted gap (eV)")
    ax.set_title(
        "(b) Semiconductors only; shaded = screening window", loc="left", fontweight="bold"
    )
    fig.suptitle(title, fontweight="bold")
    fig.tight_layout()
    return _save(fig, "fig05_parity.png")


# --------------------------------------------------------------------------
def plot_feature_importance(imp: pd.DataFrame, physical_cols: List[str], top_n: int = 22) -> str:
    top = imp.head(top_n).iloc[::-1]
    phys = set(physical_cols)
    colors = [C_CAND if f in phys else C_METAL for f in top["feature"]]

    fig, ax = plt.subplots(figsize=(8.2, 6.2))
    ax.barh(range(len(top)), top["importance_mean"], xerr=top["importance_std"],
            color=colors, error_kw={"lw": 0.7, "ecolor": "#555"})
    ax.set_yticks(range(len(top)))
    ax.set_yticklabels([f[:44] for f in top["feature"]], fontsize=7.5)
    ax.set_xlabel("permutation importance (increase in MAE, eV)")
    n_phys = sum(1 for f in top["feature"] if f in phys)
    ax.set_title(
        "Permutation importance on the held-out test set\n"
        "{} of the top {} are hand-derived physical descriptors (red)".format(n_phys, len(top)),
        loc="left", fontweight="bold",
    )
    handles = [
        Line2D([0], [0], color=C_CAND, lw=6),
        Line2D([0], [0], color=C_METAL, lw=6),
    ]
    ax.legend(handles, ["hand-derived physical", "generic (Magpie / site-resolved)"], fontsize=8)
    fig.tight_layout()
    return _save(fig, "fig06_feature_importance.png")


# --------------------------------------------------------------------------
def plot_uncertainty(
    calib: pd.DataFrame, y_true: np.ndarray, y_pred: np.ndarray, y_std: np.ndarray,
    coverage: Dict[str, float], q_coverage: Optional[Dict[str, float]] = None,
) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.3))

    ax = axes[0]
    ax.plot(calib["mean_predicted_std"], calib["rmse_in_bin"], "o-", color=C_GAP)
    lim = [0, float(max(calib["mean_predicted_std"].max(), calib["rmse_in_bin"].max())) * 1.08]
    ax.plot(lim, lim, "k--", lw=1, label="perfect calibration")
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("mean predicted $\\sigma$ (eV)")
    ax.set_ylabel("realised RMSE in bin (eV)")
    ax.legend(fontsize=8)
    ax.set_title("(a) Ensemble-variance calibration", loc="left", fontweight="bold")

    ax = axes[1]
    err = np.abs(np.asarray(y_true) - np.asarray(y_pred))
    ax.scatter(y_std, err, s=6, alpha=0.25, c=C_GAP, edgecolors="none")
    ax.set_xlabel("predicted $\\sigma$ (eV)")
    ax.set_ylabel("|actual error| (eV)")
    txt = "90% interval coverage: {:.1f}%".format(100 * coverage["coverage"])
    if q_coverage is not None:
        txt += "\nquantile 90% coverage\n(semiconductors only): {:.1f}%".format(100 * q_coverage["coverage"])
    ax.text(0.97, 0.05, txt, transform=ax.transAxes, ha="right", va="bottom", fontsize=8,
            bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="#bbb"))
    ax.set_title("(b) Uncertainty tracks error", loc="left", fontweight="bold")

    fig.suptitle("Uncertainty quantification", fontweight="bold")
    fig.tight_layout()
    return _save(fig, "fig07_uncertainty.png")


# --------------------------------------------------------------------------
def plot_active_learning(summary: pd.DataFrame, target_label: str) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.4))
    colors = {"random": C_METAL, "uncertainty": C_GAP, "greedy": C_WARN, "ucb": C_ACC}

    for strategy, grp in summary.groupby("strategy"):
        grp = grp.sort_values("round")
        c = colors.get(strategy, None)
        ax = axes[0]
        ax.plot(grp["n_labelled"], grp["rmse_mean"], "-o", ms=3, color=c, label=strategy)
        ax.fill_between(
            grp["n_labelled"], grp["rmse_mean"] - grp["rmse_std"].fillna(0),
            grp["rmse_mean"] + grp["rmse_std"].fillna(0), color=c, alpha=0.16,
        )
        ax = axes[1]
        ax.plot(grp["n_labelled"], grp["targets_mean"], "-o", ms=3, color=c, label=strategy)
        ax.fill_between(
            grp["n_labelled"], grp["targets_mean"] - grp["targets_std"].fillna(0),
            grp["targets_mean"] + grp["targets_std"].fillna(0), color=c, alpha=0.16,
        )

    axes[0].set_xlabel("materials labelled (DFT budget)")
    axes[0].set_ylabel("test RMSE (eV)")
    axes[0].set_title("(a) Surrogate accuracy vs budget", loc="left", fontweight="bold")
    axes[0].legend(fontsize=8)

    axes[1].set_xlabel("materials labelled (DFT budget)")
    axes[1].set_ylabel("targets found (cumulative)")
    axes[1].set_title("(b) Discovery: {}".format(target_label), loc="left", fontweight="bold")
    axes[1].legend(fontsize=8)

    fig.suptitle(
        "Active learning vs random acquisition (mean $\\pm$ s.d. over seeds)",
        fontweight="bold",
    )
    fig.tight_layout()
    return _save(fig, "fig08_active_learning.png")


# --------------------------------------------------------------------------
def plot_screening_funnel(funnel: pd.DataFrame) -> str:
    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    labels = list(funnel["stage"])
    values = list(funnel["n_remaining"])
    ys = np.arange(len(labels))[::-1]

    ax.barh(ys, values, color=[C_METAL] + [C_GAP] * (len(values) - 2) + [C_CAND])
    for y, v in zip(ys, values):
        ax.text(v * 1.4, y, "{:,}".format(v), va="center", fontsize=8.5, fontweight="bold")
    ax.set_yticks(ys)
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.set_xscale("log")
    ax.set_xlim(0.7, values[0] * 6)
    ax.set_xlabel("materials remaining (log scale)")
    ax.set_title(
        "Screening funnel: {:,} compositions to {} candidates".format(values[0], values[-1]),
        loc="left", fontweight="bold",
    )
    fig.tight_layout()
    return _save(fig, "fig09_screening_funnel.png")


# --------------------------------------------------------------------------
def plot_shortlist_levels(shortlist: pd.DataFrame) -> str:
    """Band-edge level diagram of the final shortlist, ordered by headroom."""
    n = len(shortlist)
    fig, ax = plt.subplots(figsize=(10.2, 5.4))
    if n == 0:
        ax.text(0.5, 0.5, "no candidates", ha="center")
        return _save(fig, "fig10_shortlist_levels.png")

    c_known = "#0b6e4f"     # green: experimentally established
    c_new = "#3b6ea5"       # blue: screening hypothesis

    for i, (_, r) in enumerate(shortlist.iterrows()):
        known = bool(r.get("known_photocatalyst", False))
        color = c_known if known else c_new
        ax.add_patch(
            plt.Rectangle(
                (i - 0.33, r["cbm_nhe"]), 0.66, r["vbm_nhe"] - r["cbm_nhe"],
                facecolor=color, alpha=0.30, edgecolor=color, lw=1.5, zorder=3,
            )
        )
        # gap value inside the bar, vertically centred
        ax.text(
            i, 0.5 * (r["cbm_nhe"] + r["vbm_nhe"]), "{:.1f} eV".format(r["gap gllbsc"]),
            ha="center", va="center", fontsize=7.8, color="#1a1a1a",
            fontweight="bold", zorder=6,
        )

    ax.axhline(config.E_H2, color=C_ACC, lw=1.7, zorder=4)
    ax.axhline(config.E_O2, color=C_CAND, lw=1.7, zorder=4)

    lo = float(shortlist["cbm_nhe"].min()) - 0.45
    hi = float(shortlist["vbm_nhe"].max()) + 0.40
    ax.set_ylim(hi, lo)  # inverted: more positive downward
    ax.set_xlim(-0.75, n - 0.25)

    # Redox labels placed in the empty left margin, clear of every bar.
    ax.text(-0.70, config.E_H2 - 0.06, "H$^+$/H$_2$  (0 V)", fontsize=8,
            color=C_ACC, va="bottom", fontweight="bold", zorder=7)
    ax.text(-0.70, config.E_O2 + 0.08, "O$_2$/H$_2$O  (1.23 V)", fontsize=8,
            color=C_CAND, va="top", fontweight="bold", zorder=7)

    ax.set_xticks(range(n))
    ax.set_xticklabels(shortlist["formula"], rotation=40, ha="right", fontsize=8.5)
    ax.set_ylabel("energy (V vs NHE)")
    handles = [Line2D([0], [0], color=c_known, lw=7), Line2D([0], [0], color=c_new, lw=7)]
    ax.legend(
        handles,
        ["experimentally known photocatalyst", "screening hypothesis"],
        fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2,
    )
    ax.set_title(
        "Shortlisted candidates, ranked by bottleneck overpotential headroom\n"
        "bars span VBM to CBM; every bar encloses both redox levels",
        loc="left", fontweight="bold",
    )
    fig.tight_layout()
    return _save(fig, "fig10_shortlist_levels.png")
