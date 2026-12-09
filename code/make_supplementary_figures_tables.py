"""
make_supplementary_figures_tables.py
------------------------------------
Generate the supplementary FIGURES (per-measure distribution histograms) and the
three supplementary TABLES (classification, convergent validity, kinematic
parameters).

Two ways to run (choose exactly one of --dataset / --skip-inference):
    # 1) run the models on the dataset, then build the supplementary outputs
    python make_supplementary_figures_tables.py --dataset /path/to/datadir/Neuromuscular_OpenCap_Dataset \\
                                                --demographics /path/to/nmd_opencap_participant_info.csv
    # 2) skip inference; build straight from the shipped precomputed CSVs
    python make_supplementary_figures_tables.py --skip-inference \\
                                                --demographics /path/to/nmd_opencap_participant_info.csv

Mode 1 calls inference_models.py to write the prediction CSVs to
runs/<run-name>/severity_csvs/; mode 2 reads them from
runs/<run-name>/severity_csvs/precomputed/. Writes:
    runs/<run-name>/results/supp_figures/  supplementary_fig1_distributions.{png,pdf}
    runs/<run-name>/results/supp_tables/   supplementary_table{1,2,3}_*.csv
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # headless: build figures to files, never open windows
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.metrics import (roc_auc_score, average_precision_score,
                             balanced_accuracy_score, brier_score_loss)
from sklearn.linear_model import LogisticRegression


def view_sequentially(paths):
    """Show each image in a window; CLOSING it advances to the next (blocking
    plt.show() per image, like the old paper1_code flow). Falls back to opening
    all in the OS default viewer if no interactive matplotlib backend exists."""
    import sys, subprocess
    import matplotlib.image as mpimg
    if not paths:
        return
    plt.close("all")   # close the Agg figures so switch_backend doesn't warn
    for backend in ("MacOSX", "QtAgg", "TkAgg"):
        try:
            plt.switch_backend(backend)
            for p in paths:
                fig = plt.figure()
                try:
                    fig.canvas.manager.set_window_title(os.path.basename(p))
                except Exception:
                    pass
                ax = fig.add_axes([0, 0, 1, 1]); ax.imshow(mpimg.imread(p)); ax.axis("off")
                plt.show()      # blocks until this window is closed; then the next opens
            return
        except Exception:
            continue
    for p in paths:            # no interactive backend — open all in the OS viewer
        try:
            if sys.platform == "darwin":
                subprocess.run(["open", p], check=False)
            elif sys.platform.startswith("win"):
                os.startfile(p)
            else:
                subprocess.run(["xdg-open", p], check=False)
        except Exception:
            pass


# Paths are set from the CLI in __main__.
DEMO = None    # participant-info CSV (subid, visit, diag, ...)
FIG_DIR = None  # runs/<run-name>/results/supp_figures

# Same nine measures as Table 2, in the same order.
MEAS = [
    ("age",         "Age (years)"),
    ("height",      "Height (m)"),
    ("weight",      "Weight (kg)"),
    ("tft_10mwrt",  "10 m run time (s)"),
    ("tft_10mwt",   "10 m walk time (s)"),
    ("tft_tug",     "TUG time (s)"),
    ("tft_5xsts",   "5xSTS time (s)"),
    ("brooke",      "Brooke score"),
    ("activ_logit", "ACTIVLIM Score"),
]
COLORS = {"NMD": "#d1495b", "CTL": "#64748b"}
# OOF (validation) vs held-out test colours, matching the main figures.
VALID_COLOR = "#4f6fa8"
TEST_COLOR  = "#2aa876"


# ── Supp. Fig 1 — measure distribution histograms ─────────────────────────────

def load_visit_level(path):
    """One row per visit, with group (NMD/CTL). Measures are NOT aggregated."""
    df = pd.read_csv(path)
    df["grp"] = np.where(df["diag"].astype(str).str.upper().str.strip() == "CTL",
                         "CTL", "NMD")
    for c, _ in MEAS:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def make_supp_fig1_distributions():
    pp = load_visit_level(DEMO)
    fig, axes = plt.subplots(3, 3, figsize=(12, 10), dpi=200)
    axes = axes.ravel()
    for i, (c, lab) in enumerate(MEAS):
        ax = axes[i]
        nmd = pp.loc[pp.grp == "NMD", c].dropna()
        ctl = pp.loc[pp.grp == "CTL", c].dropna()
        both = pd.concat([nmd, ctl])
        lo, hi = np.nanmin(both), np.nanmax(both)
        if c == "brooke":
            # Brooke is an ordinal score: integer-centered bins so each bar sits
            # on a whole value, and integer ticks (2,3,4,5,6 — no half-steps).
            ilo, ihi = int(np.floor(lo)), int(np.ceil(hi))
            bins = np.arange(ilo - 0.5, ihi + 1.5, 1)
        else:
            bins = np.linspace(lo, hi, 22)
        ax.hist(nmd, bins=bins, density=False, alpha=0.6, color=COLORS["NMD"],
                label=f"NMD ({len(nmd)} visits)", edgecolor="white", linewidth=0.3)
        ax.hist(ctl, bins=bins, density=False, alpha=0.6, color=COLORS["CTL"],
                label=f"CTL ({len(ctl)} visits)", edgecolor="white", linewidth=0.3)
        # subplot label under the panel (acts as the x-axis title)
        ax.set_xlabel(lab, fontsize=11, color="0.2")
        if c == "brooke":
            ax.set_xticks(np.arange(ilo, ihi + 1))
        ax.set_ylabel("Number of visits" if i % 3 == 0 else "", fontsize=11, color="0.4")
        ax.legend(frameon=False, fontsize=9, loc="best")
        for s in ["top", "right"]:
            ax.spines[s].set_visible(False)
        ax.tick_params(labelsize=10)
    fig.suptitle("Distribution of visit-level demographic and functional measures",
                 fontsize=13, y=1.0)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        out = os.path.join(FIG_DIR, f"supplementary_fig1_distributions.{ext}")
        fig.savefig(out, dpi=200, bbox_inches="tight")
    print("saved", os.path.join(FIG_DIR, "supplementary_fig1_distributions.png"))
    plt.close(fig)


# ── Supp. Figs 2 & 3 — classifier operating point + calibration ───────────────
# These describe the deployed 5-fold Transformer ensemble. Two prediction
# samples are used: the pooled out-of-fold (OOF) validation set
# (oof_validation_severity_transformer_<run>.csv: label, logit, fold, subid) and
# the held-out test set (the Transformer test CSV: true_label, prob_disease_mean,
# subid). OOF is the better-powered sample for calibration (far more controls),
# so it carries the recalibration panel; the small test set appears only where it
# is reliable. THR (0.5) is the shared decision threshold.

def _op_metrics(y, p, thr=None):
    """Confusion-matrix counts + sensitivity/specificity/PPV/NPV at `thr`."""
    thr = THR if thr is None else thr
    yp = (p >= thr).astype(int)
    tp = int(((yp == 1) & (y == 1)).sum()); fp = int(((yp == 1) & (y == 0)).sum())
    tn = int(((yp == 0) & (y == 0)).sum()); fn = int(((yp == 0) & (y == 1)).sum())
    sd = lambda a, b: a / b if b else np.nan
    return dict(TP=tp, FP=fp, TN=tn, FN=fn,
                sens=sd(tp, tp + fn), spec=sd(tn, tn + fp),
                ppv=sd(tp, tp + fp), npv=sd(tn, tn + fn),
                bacc=0.5 * (sd(tp, tp + fn) + sd(tn, tn + fp)))


def _cluster_boot_ci(y, p, ids, keys, thr=None, n_boot=5000, seed=17):
    """Participant-clustered 95% bootstrap CIs for the _op_metrics in `keys`
    (printed for the caption; the figure itself shows point estimates)."""
    thr = THR if thr is None else thr
    ids = np.asarray(ids); uniq = np.unique(ids)
    where = {u: np.flatnonzero(ids == u) for u in uniq}
    rng = np.random.default_rng(seed); acc = {k: [] for k in keys}
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=uniq.size, replace=True)
        idx = np.concatenate([where[u] for u in pick]); m = _op_metrics(y[idx], p[idx], thr)
        for k in keys:
            if np.isfinite(m[k]): acc[k].append(m[k])
    return {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))
            for k, v in acc.items() if v}


def _logit(p):   p = np.clip(p, 1e-6, 1 - 1e-6); return np.log(p / (1 - p))
def _sigmoid(z): return 1.0 / (1.0 + np.exp(-z))


def _platt_fit(z, y):
    """Platt / logistic recalibration map on a score axis `z`. C=1e9 ≈ unpenalised
    (robust across sklearn versions that differ on penalty='none')."""
    return LogisticRegression(C=1e9, solver="lbfgs", max_iter=1000).fit(z.reshape(-1, 1), y)


def _cal_slope(y, p):
    """Cox calibration slope: logistic fit of outcome on the predicted logit
    (slope 1 = perfectly calibrated spread)."""
    return float(_platt_fit(_logit(p), y).coef_[0, 0])


def _ece(y, p, n_bins=10):
    """Expected calibration error (equal-width bins)."""
    e = np.linspace(0, 1, n_bins + 1); s = 0.0
    for i in range(n_bins):
        sel = (p >= e[i]) & (p < e[i + 1]) if i < n_bins - 1 else (p >= e[i]) & (p <= e[i + 1])
        if sel.sum():
            s += sel.mean() * abs(y[sel].mean() - p[sel].mean())
    return s


def _reliability_pts(y, p, n_bins=10):
    """Quantile-binned reliability points: (mean predicted, observed freq)."""
    q = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)))
    xs, ys = [], []
    for i in range(len(q) - 1):
        sel = (p >= q[i]) & (p < q[i + 1]) if i < len(q) - 2 else (p >= q[i]) & (p <= q[i + 1])
        if sel.sum():
            xs.append(p[sel].mean()); ys.append(y[sel].mean())
    return np.array(xs), np.array(ys)


def _load_test_transformer():
    """Held-out test ensemble: (y, prob_disease_mean, subid)."""
    d = pd.read_csv(RUNS["Transformer"])
    return (d["true_label"].astype(int).to_numpy(),
            d["prob_disease_mean"].astype(float).to_numpy(),
            d["subid"].astype(str).to_numpy())


def _load_oof_transformer():
    """Pooled OOF validation: (y, prob, fold). Returns None if the CSV is absent."""
    path = RUNS["Transformer"].replace("test_severity_transformer",
                                       "oof_validation_severity_transformer")
    if not os.path.isfile(path):
        print(f"  [skip] OOF CSV not found: {path}")
        return None
    d = pd.read_csv(path)
    return (d["label"].astype(int).to_numpy(),
            _sigmoid(d["logit"].astype(float).to_numpy()),
            d["fold"].astype(int).to_numpy(),
            d["subid"].astype(str).to_numpy())


def _style_axes(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("0.65"); ax.spines[s].set_linewidth(0.8)
    ax.tick_params(axis="both", which="major", labelsize=10, colors="0.25", width=0.8)
    ax.grid(False)


def _panel_label(ax, label, x=-0.05, y=1.02, size=15):
    ax.text(x, y, label, transform=ax.transAxes, fontsize=size, fontweight="bold",
            va="bottom", ha="right", color="0.2")


def make_supp_fig2_confusion():
    """Confusion matrices (OOF + held-out test) with sensitivity, specificity,
    PPV and NPV read off the matrix margins. Counts, prevalence and 95% CIs are
    printed for the caption."""
    oof = _load_oof_transformer()
    data = []
    if oof is not None:
        data.append(("Out-of-fold validation", oof[0], oof[1], oof[3]))
    yt, pt, idst = _load_test_transformer()
    data.append(("Held-out test", yt, pt, idst))

    from matplotlib.patches import Rectangle
    fig, axes = plt.subplots(1, len(data), figsize=(4.6 * len(data), 4.4), dpi=200)
    axes = np.atleast_1d(axes)
    for ax, (name, y, p, ids), lab in zip(axes, data, ["a", "b", "c"]):
        m = _op_metrics(y, p)
        cells = {(0, 0): ("TN", COLORS["CTL"]), (0, 1): ("FP", None),
                 (1, 0): ("FN", None),          (1, 1): ("TP", COLORS["NMD"])}
        strong = max(m["TN"], m["TP"]) or 1
        for (i, j), (key, color) in cells.items():
            v = m[key]
            if color:
                fc = color; alpha = 0.22 + 0.60 * (v / strong); tcol = "white" if alpha > 0.55 else "0.15"
            else:
                fc = "0.90"; alpha = 1.0; tcol = "0.45"
            ax.add_patch(Rectangle((j, 1 - i), 1, 1, facecolor=fc, alpha=alpha,
                                   edgecolor="white", lw=2.5))
            ax.text(j + 0.5, 1 - i + 0.5, f"{v}", ha="center", va="center",
                    fontsize=21, fontweight="bold", color=tcol)
        margins = dict(sens=("Sensitivity", 2.10, 0.5), spec=("Specificity", 2.10, 1.5),
                       npv=("NPV", 0.5, -0.28), ppv=("PPV", 1.5, -0.28))
        for k, (mlab, mx, my) in margins.items():
            ax.text(mx, my, f"{mlab}\n{m[k]:.2f}", ha=("left" if mx > 2 else "center"),
                    va="center", fontsize=9.5, color="0.3", linespacing=1.3)
        ax.set_xlim(0, 3.05); ax.set_ylim(-0.75, 2); ax.set_aspect("equal")
        ax.set_xticks([0.5, 1.5]); ax.set_xticklabels(["Control", "NMD"])
        ax.set_yticks([0.5, 1.5]); ax.set_yticklabels(["NMD", "Control"], rotation=90, va="center")
        ax.set_xlabel("Predicted", fontsize=11, color="0.2")
        ax.set_ylabel("Actual", fontsize=11, color="0.2")
        ax.tick_params(length=0, labelsize=10, colors="0.25")
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(name, fontsize=12, color="0.2", pad=10)
        _panel_label(ax, lab, x=0.0, y=1.04)
        # caption numbers
        n = len(y); npos = int((y == 1).sum()); nneg = int((y == 0).sum())
        cap = f"  [{name}] {n} visits (NMD={npos}, CTL={nneg}), prevalence={y.mean():.2f}"
        if ids is not None:
            cap += f", participants={len(np.unique(ids))}"
            ci = _cluster_boot_ci(y, p, ids, ["sens", "spec", "ppv", "npv", "bacc"])
            cap += "".join(f"\n      {k}={m[k]:.2f} [{ci[k][0]:.2f}, {ci[k][1]:.2f}]"
                           for k in ["sens", "spec", "ppv", "npv", "bacc"])
        print(cap)

    fig.tight_layout(w_pad=3.0)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG_DIR, f"supplementary_fig2_confusion.{ext}"),
                    dpi=200, bbox_inches="tight")
    print("saved", os.path.join(FIG_DIR, "supplementary_fig2_confusion.png"))
    plt.close(fig)


def make_supp_fig3_calibration():
    """Reliability diagrams for the predicted NMD probability: (a) raw scores
    (OOF + test); (b) after out-of-fold (leave-one-fold-out) Platt recalibration.
    The test set (few controls) is too small to re-estimate a reliability curve,
    so panel b shows OOF only. Brier/ECE/slope are printed for the caption."""
    oof = _load_oof_transformer()
    if oof is None:
        print("  [skip] Supp Fig 3: OOF CSV required for calibration.")
        return
    y_oof, p_oof, fold, _ = oof
    z_oof = _logit(p_oof)
    yt, pt, _ = _load_test_transformer()

    # OOF recalibration: leave-one-fold-out Platt (fit on K-1 folds, apply to held-out fold)
    p_oof_cal = np.empty_like(p_oof)
    for f in np.unique(fold):
        tr, te = fold != f, fold == f
        p_oof_cal[te] = _platt_fit(z_oof[tr], y_oof[tr]).predict_proba(z_oof[te].reshape(-1, 1))[:, 1]

    def _lab(name, y, p):
        return f"{name} (ECE {_ece(y, p):.2f}, slope {_cal_slope(y, p):.2f})"

    panels = [("Raw probabilities",
               [("Out-of-fold validation", y_oof, p_oof, VALID_COLOR, "o"),
                ("Held-out test",          yt,    pt,    TEST_COLOR,  "s")]),
              ("After recalibration (Platt)",
               [("Out-of-fold validation", y_oof, p_oof_cal, VALID_COLOR, "o")])]

    fig, axes = plt.subplots(1, 2, figsize=(10.0, 5.2), dpi=200)
    for ax, (title, series), pl in zip(axes, panels, ["a", "b"]):
        ax.plot([0, 1], [0, 1], ls="--", color="0.6", lw=1, zorder=1)
        for name, y, p, c, mk in series:
            xs, ys = _reliability_pts(y, p)
            ax.plot(xs, ys, color=c, marker=mk, ms=6.5, lw=1.9, label=_lab(name, y, p), zorder=3)
        ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.02); ax.set_aspect("equal")
        ax.set_xlabel("Mean predicted probability (NMD)", fontsize=11, color="0.2")
        ax.set_ylabel("Observed NMD frequency", fontsize=11, color="0.2")
        ax.set_title(title, fontsize=12, color="0.2", y=1.02)
        _style_axes(ax)
        ax.legend(frameon=False, loc="upper left", fontsize=9)
        _panel_label(ax, pl, x=-0.05, y=1.02)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG_DIR, f"supplementary_fig3_calibration.{ext}"),
                    dpi=200, bbox_inches="tight")
    print("saved", os.path.join(FIG_DIR, "supplementary_fig3_calibration.png"))
    for nm, y, p in [("OOF raw", y_oof, p_oof), ("OOF recalibrated", y_oof, p_oof_cal),
                     ("Test raw", yt, pt)]:
        print(f"  [{nm}] Brier={brier_score_loss(y, p):.3f} ECE={_ece(y, p):.3f} "
              f"slope={_cal_slope(y, p):.2f}")
    plt.close(fig)


def generate_supp_figures():
    print("-- Supplementary Fig 1: measure distribution histograms --")
    make_supp_fig1_distributions()
    print("-- Supplementary Fig 2: confusion matrices / operating-point metrics --")
    make_supp_fig2_confusion()
    print("-- Supplementary Fig 3: probability calibration --")
    make_supp_fig3_calibration()



# ══════════════════════════════════════════════════════════════════════════════
#  SUPPLEMENTARY TABLES (Transformer vs SVM vs MLP + kinematic parameters)
# ══════════════════════════════════════════════════════════════════════════════

OUTDIR = None   # runs/<run-name>/results/supp_tables (set in __main__)

MODELS = ["Transformer", "SVM", "MLP"]
THR    = 0.5   # decision threshold for bACC (common rule across models)

# All three models' predictions are the run's de-identified test CSVs (keyed
# subid/visit); clinical data comes from participant_info. Both are located by
# configure() below. bACC uses the fixed 0.5 threshold above.


# ══════════════════════════════════════════════════════════════════════════════
#  Shared load / align + paired bootstrap (formerly compare_model_stats.py)
# ══════════════════════════════════════════════════════════════════════════════

# Model test-prediction CSVs + clinical source, set per run by configure().
RUNS = {}          # {"Transformer": csv, "SVM": csv, "MLP": csv}
REDCAP_CSV = None  # participant-info CSV (clinical measures, keyed subid/visit)

# Clinical measures for the severity-score comparison: (column, label, flip).
CLINICAL = [
    ("activ_logit",  "ACTIVLIM",      True),
    ("tft_tug",      "TUG-cone",      False),
    ("tft_5xsts",    "5xSTS",         False),
    ("tft_10mwt",    "10m walk time", False),
    ("tft_10mwrt",   "10m run time",  False),
]

K       = 5
N_BOOT  = 5000
SEED    = 17
# Resampling unit for the paired bootstrap. True -> cluster bootstrap by
# PARTICIPANT (draw participants with replacement, keep all of their visits),
# matching the main-text figures; False -> resample VISITS.
CLUSTER_BY_PARTICIPANT = True


def configure(run_dir, demographics, csv_dir=None):
    """Point RUNS/REDCAP_CSV at a run's prediction CSVs + the demographics CSV.
    RUNS keys the three models to <csv_dir>/test_severity_<model>_<run>.csv;
    csv_dir defaults to runs/<run>/severity_csvs (pass severity_csvs/precomputed
    for the shipped CSVs)."""
    run_name = os.path.basename(os.path.normpath(run_dir))
    csvs = csv_dir if csv_dir else os.path.join(run_dir, "severity_csvs")
    global RUNS, REDCAP_CSV
    RUNS = {
        "Transformer": os.path.join(csvs, f"test_severity_transformer_{run_name}.csv"),
        "SVM":         os.path.join(csvs, f"test_severity_svm_{run_name}.csv"),
        "MLP":         os.path.join(csvs, f"test_severity_mlp_{run_name}.csv"),
    }
    REDCAP_CSV = os.path.expanduser(demographics)
    return RUNS, REDCAP_CSV


def clustered_paired_boot(fn, ids, n_boot=N_BOOT, seed=SEED, cluster=None):
    """Bootstrap the DIFFERENCE fn(idx) between two models. PAIRED: each draw is
    ONE index set evaluated for both models, so correlated errors cancel in the
    difference. Resampling unit follows CLUSTER_BY_PARTICIPANT (or `cluster`):
    visits by default, participants if enabled. Returns
    (point estimate, lo, hi, share of draws with diff > 0)."""
    cluster = CLUSTER_BY_PARTICIPANT if cluster is None else cluster
    ids = np.asarray(ids)
    n   = len(ids)
    rng = np.random.default_rng(seed)
    point = fn(np.arange(n))
    draws = []
    if cluster:
        uniq  = np.unique(ids)
        where = {u: np.flatnonzero(ids == u) for u in uniq}
        for _ in range(n_boot):
            pick = rng.choice(uniq, size=uniq.size, replace=True)
            idx  = np.concatenate([where[u] for u in pick])
            d = fn(idx)
            if d is not None and np.isfinite(d):
                draws.append(d)
    else:
        for _ in range(n_boot):
            idx = rng.choice(n, size=n, replace=True)
            d = fn(idx)
            if d is not None and np.isfinite(d):
                draws.append(d)
    draws = np.asarray(draws)
    if draws.size == 0:
        return point, np.nan, np.nan, np.nan
    return (point, float(np.percentile(draws, 2.5)),
            float(np.percentile(draws, 97.5)), float((draws > 0).mean()))


def load_all():
    """Load the three models' test CSVs, align them to the shared visits (keyed
    subid/visit), and return (aligned, y, ids, order)."""
    dfs = {}
    for name, path in RUNS.items():
        if not os.path.exists(path):
            print(f"  [skip] {name}: {path} not found")
            continue
        d = pd.read_csv(path)
        d["subid"] = d["subid"].astype(str).str.strip()
        d["visit"] = d["visit"].astype(int)
        dfs[name] = d
    if len(dfs) < 2:
        raise SystemExit("Need at least two runs to compare.")
    key = ["subid", "visit"]
    common = None
    for d in dfs.values():
        s = set(map(tuple, d[key].values))
        common = s if common is None else (common & s)
    common = sorted(common)
    print(f"Shared test visits across {len(dfs)} models: {len(common)}")
    aligned = {}
    order = pd.DataFrame(common, columns=key)
    for name, d in dfs.items():
        aligned[name] = order.merge(d, on=key, how="left").reset_index(drop=True)
    ref = aligned[list(aligned)[0]]
    y   = ref["true_label"].astype(int).to_numpy()
    ids = ref["subid"].to_numpy()
    print(f"  participants={len(np.unique(ids))}  "
          f"NMD={int((y==1).sum())} visits  CTL={int((y==0).sum())} visits")
    return aligned, y, ids, order


# ══════════════════════════════════════════════════════════════════════════════
#  Supp. Table 1 & 2 data (Transformer vs SVM vs MLP)
# ══════════════════════════════════════════════════════════════════════════════

def _metric(name, yy, p):
    if name == "AUROC":
        return roc_auc_score(yy, p)
    if name == "AUPRC":
        return average_precision_score(yy, p)
    return balanced_accuracy_score(yy, (p >= THR).astype(int))


def compute_classification(aligned, y, ids):
    # Both sections describe the five-model ENSEMBLE (the deployed predictor),
    # with the same bootstrap-over-visits uncertainty method.
    ens = {n: aligned[n]["prob_disease_mean"].astype(float).to_numpy() for n in MODELS}

    # Section 1 — ensemble metric per model, with a 95% bootstrap CI over visits
    secA = []
    for m in ["AUROC", "AUPRC", "bACC"]:
        row = []
        for name in MODELS:
            def f(idx, pm=ens[name], m=m):
                yy = y[idx]
                if np.unique(yy).size < 2:
                    return None
                return _metric(m, yy, pm[idx])
            d, lo, hi, _ = clustered_paired_boot(f, ids)
            row.append(f"{d:.2f} [{lo:.2f}, {hi:.2f}]")
        secA.append((m, row))

    # Section 2 — difference in the ENSEMBLE metric vs the Transformer
    secB = []
    for m in ["AUROC", "AUPRC", "bACC"]:
        row = ["reference"]
        for name in ["SVM", "MLP"]:
            def f(idx, pm=ens[name], pt=ens["Transformer"], m=m):
                yy = y[idx]
                if np.unique(yy).size < 2:
                    return None
                return _metric(m, yy, pm[idx]) - _metric(m, yy, pt[idx])
            d, lo, hi, _ = clustered_paired_boot(f, ids)
            star = "*" if lo * hi > 0 else ""   # CI excludes 0 -> significant
            row.append(f"{d:+.2f} [{lo:+.2f}, {hi:+.2f}]{star}")
        secB.append((m, row))

    return [("Ensemble test-set performance  [95% CI]", secA),
            ("Difference vs Transformer  [95% CI]", secB)]


def compute_convergent(aligned, ids):
    # All clinical measures (TFTs + ACTIVLIM Rasch logit) come straight from the
    # public participant-info table, keyed on (subid, visit). No crosswalk / PII.
    rc = pd.read_csv(REDCAP_CSV)
    rc["subid"] = rc["subid"].astype(str).str.strip()
    rc["visit"] = rc["visit"].astype(int)
    clinical = CLINICAL

    sev = {n: aligned[n][["subid", "visit", "logit_severity_mean"]].merge(
              rc, on=["subid", "visit"], how="left") for n in MODELS}

    secA, secB = [], []
    for col, label, flip in clinical:
        if col not in rc.columns:
            continue
        sgn = -1.0 if flip else 1.0
        ok = sev["Transformer"][col].notna().to_numpy()
        n = int(ok.sum())

        rowA = []
        for name in MODELS:
            s = sev[name]
            r = stats.spearmanr(s.loc[ok, "logit_severity_mean"], s.loc[ok, col]).statistic
            rowA.append(f"{sgn * r:.2f}")
        secA.append((f"{label}  (n={n})", rowA))

        rowB, ids_ok = ["reference"], ids[ok]
        for name in ["SVM", "MLP"]:
            sa = sev[name].loc[ok, ["logit_severity_mean", col]].to_numpy()
            sb = sev["Transformer"].loc[ok, ["logit_severity_mean", col]].to_numpy()
            def f(idx, sa=sa, sb=sb, sgn=sgn):
                if np.unique(sa[idx, 1]).size < 3:
                    return None
                ra = stats.spearmanr(sa[idx, 0], sa[idx, 1]).statistic
                rb = stats.spearmanr(sb[idx, 0], sb[idx, 1]).statistic
                return sgn * (ra - rb)
            d, lo, hi, _ = clustered_paired_boot(f, ids_ok)
            star = "*" if lo * hi > 0 else ""   # CI excludes 0 -> significant
            rowB.append(f"{d:+.2f} [{lo:+.2f}, {hi:+.2f}]{star}")
        secB.append((label, rowB))

    return [("Spearman ρ between clinical measures and severity score", secA),
            ("Δρ vs Transformer  [95% CI]", secB)]


def save_comparison_csv(sections, out_path):
    """Two-section comparison table (model columns) -> CSV."""
    csv_rows = []
    for sec_title, rows in sections:
        for label, vals in rows:
            csv_rows.append([sec_title, label] + list(vals))
    pd.DataFrame(csv_rows, columns=["Section", "Measure"] + MODELS).to_csv(
        out_path, index=False)
    print("saved", out_path)


# ══════════════════════════════════════════════════════════════════════════════
#  Supp. Table 3 — kinematic parameters
# ══════════════════════════════════════════════════════════════════════════════

# (opensim_coordinate, human-readable name, segment). The opensim_coordinate is
# checked against dataset.EXPECTED_COLUMNS so the list can't drift.
# Each row is one kinematic parameter: (OpenSim coordinate, description, segment,
# bilateral?). Bilateral parameters map to two OpenSim coordinates — the base name
# suffixed "_r" and "_l" — and are listed once with side "L/R"; axial/pelvis
# parameters map to a single coordinate (the name verbatim). The expanded set of
# coordinates equals the 33 model inputs (dataset.EXPECTED_COLUMNS); see
# kinematic_coord_codes() / the count check in save_kinematic_csv().
KINEMATIC = [
    ("pelvis_tilt",      "Pelvis tilt",                          "Pelvis",     False),
    ("pelvis_list",      "Pelvis list",                          "Pelvis",     False),
    ("pelvis_rotation",  "Pelvis rotation",                      "Pelvis",     False),
    ("pelvis_tx",        "Pelvis anterior/posterior translation","Pelvis",     False),
    ("pelvis_ty",        "Pelvis vertical translation",          "Pelvis",     False),
    ("pelvis_tz",        "Pelvis mediolateral translation",      "Pelvis",     False),
    ("lumbar_extension", "Lumbar extension",                     "Trunk",      False),
    ("lumbar_bending",   "Lumbar bending",                       "Trunk",      False),
    ("lumbar_rotation",  "Lumbar rotation",                      "Trunk",      False),
    ("hip_flexion",      "Hip flexion",                          "Lower limb", True),
    ("hip_adduction",    "Hip adduction",                        "Lower limb", True),
    ("hip_rotation",     "Hip rotation",                         "Lower limb", True),
    ("knee_angle",       "Knee flexion",                         "Lower limb", True),
    ("ankle_angle",      "Ankle dorsiflexion",                   "Lower limb", True),
    ("subtalar_angle",   "Subtalar angle",                       "Lower limb", True),
    ("mtp_angle",        "MTP angle",                            "Lower limb", True),
    ("arm_flex",         "Arm flexion",                          "Upper limb", True),
    ("arm_add",          "Arm adduction",                        "Upper limb", True),
    ("arm_rot",          "Arm rotation",                         "Upper limb", True),
    ("elbow_flex",       "Elbow flexion",                        "Upper limb", True),
    ("pro_sup",          "Forearm pronation/supination",         "Upper limb", True),
]

# Segment order for the rendered table (top -> bottom).
KINEMATIC_SEGMENTS = ["Pelvis", "Trunk", "Lower limb", "Upper limb"]


def kinematic_coord_codes(rows=KINEMATIC):
    """Expand the compact parameter list to the full OpenSim coordinate codes:
    bilateral -> base+'_r', base+'_l'; otherwise the name verbatim."""
    codes = []
    for base, _desc, _seg, bilat in rows:
        codes += ([f"{base}_r", f"{base}_l"] if bilat else [base])
    return codes


def save_kinematic_csv(rows, out_path):
    # assert the expanded coordinate set matches the model input (33 coords)
    try:
        from dataset import EXPECTED_COLUMNS
        listed = kinematic_coord_codes(rows)
        miss, extra = set(EXPECTED_COLUMNS) - set(listed), set(listed) - set(EXPECTED_COLUMNS)
        if miss or extra:
            print(f"  [warn] kinematic table out of sync: missing={sorted(miss)} extra={sorted(extra)}")
        elif len(listed) != len(EXPECTED_COLUMNS):
            print(f"  [warn] coordinate count {len(listed)} != {len(EXPECTED_COLUMNS)} model inputs")
    except Exception as e:
        print(f"  [warn] could not verify against dataset.EXPECTED_COLUMNS: {e}")
    # One row per parameter; bilateral parameters carry side "L/R", axial "--".
    pd.DataFrame([(base, desc, "L/R" if bilat else "--", seg)
                  for base, desc, seg, bilat in rows],
                 columns=["OpenSim coordinate", "Kinematic Parameter", "Side", "Segment"]
                 ).to_csv(out_path, index=False)
    print("saved", out_path)


def generate_supp_tables():
    aligned, y, ids, order = load_all()

    print("\nSupp. Table 1 — classification (Transformer vs SVM vs MLP)")
    save_comparison_csv(
        compute_classification(aligned, y, ids),
        os.path.join(OUTDIR, "supplementary_table1_model_classification.csv"))

    print("\nSupp. Table 2 — convergent validity (Transformer vs SVM vs MLP)")
    save_comparison_csv(
        compute_convergent(aligned, ids),
        os.path.join(OUTDIR, "supplementary_table2_model_convergent_validity.csv"))

    print(f"\nSupp. Table 3 — kinematic parameters "
          f"({len(KINEMATIC)} parameters, {len(kinematic_coord_codes())} model inputs)")
    save_kinematic_csv(
        KINEMATIC,
        os.path.join(OUTDIR, "supplementary_table3_kinematic_parameters.csv"))



if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description="Generate the supplementary figure (measure distributions) and the "
                    "three supplementary tables for a run (default: pretrained; "
                    "pass --run-name to target another).",
        epilog=(
            "two ways to run (choose exactly one of --dataset / --skip-inference):\n"
            "  1) inference:      --dataset <DIR> --demographics <CSV>\n"
            "       runs the trained models on the dataset (via inference_models.py),\n"
            "       saves the prediction CSVs to runs/<run-name>/severity_csvs/,\n"
            "       then builds the supplementary figure + tables.\n"
            "  2) skip inference: --skip-inference --demographics <CSV>\n"
            "       skips the models and builds them from a run's existing CSVs\n"
            "       (pretrained: runs/pretrained/severity_csvs/precomputed/; any other run:\n"
            "       runs/<run-name>/severity_csvs/).\n\n"
            "Inference writes each run's prediction CSVs to runs/<run-name>/severity_csvs/;\n"
            "the precomputed/ subdir exists only for the shipped pretrained run.\n\n"
            "inputs:\n"
            "  --dataset       Path to root of Neuromuscular_OpenCap_Dataset downloaded from Zenodo\n"
            "                  (e.g. ../datadir/Neuromuscular_OpenCap_Dataset).\n"
            "                  Dataset root should have structure sub-*/visit-*/ses-*/Kinematics/*.mot)\n"
            "  --demographics  path to participant info CSV downloaded from Zenodo\n"
            "                  (e.g. ../datadir/nmd_opencap_participant_info.csv)\n"
            "                  (columns: subid, visit, diag, split)\n"
            "  --skip-inference build from a run's existing CSVs instead of running the models:\n"
            "                  runs/pretrained/severity_csvs/precomputed/ for --run-name pretrained,\n"
            "                  or runs/<run-name>/severity_csvs/ for any other run\n"
            "  --run-name      which run under runs/ to use (default: pretrained); applies to both\n"
            "                  modes. With --dataset, inference reads runs/<run-name>/models and\n"
            "                  writes CSVs to runs/<run-name>/severity_csvs/ (supplementary outputs\n"
            "                  to runs/<run-name>/results/). With --skip-inference, keep it pretrained\n"
            "                  (the shipped precomputed run)\n\n"
            "examples:\n"
            "  python make_supplementary_figures_tables.py --dataset datadir/Neuromuscular_OpenCap_Dataset \\\n"
            "      --demographics datadir/nmd_opencap_participant_info.csv\n"
            "  python make_supplementary_figures_tables.py --skip-inference \\\n"
            "      --demographics datadir/nmd_opencap_participant_info.csv\n"))
    ap.add_argument("--demographics", required=True, metavar="CSV",
                    help="participant-info CSV (diag + measures / clinical, keyed subid/visit)")
    ap.add_argument("--dataset", metavar="DIR",
                    help="dataset root (.../datadir/Neuromuscular_OpenCap_Dataset); "
                         "runs inference to generate the prediction CSVs")
    ap.add_argument("--skip-inference", action="store_true",
                    help="skip inference and build from a run's existing CSVs instead of "
                         "running the models: runs/pretrained/severity_csvs/precomputed/ for "
                         "--run-name pretrained, or runs/<run-name>/severity_csvs/ otherwise")
    ap.add_argument("--run-name", default="pretrained", metavar="NAME",
                    help="which run under runs/ to use (default: pretrained); applies to both "
                         "modes. With --dataset, inference reads runs/<run-name>/models and writes "
                         "CSVs to runs/<run-name>/severity_csvs/ (supplementary outputs to "
                         "runs/<run-name>/results/) — use the --run-name you trained with (e.g. "
                         "hrnet_all). With --skip-inference, keep it pretrained.")
    args = ap.parse_args()

    # Exactly one of --dataset / --skip-inference.
    if bool(args.dataset) == bool(args.skip_inference):
        ap.error("provide exactly one of:\n"
                 "  --dataset <DIR> --demographics <CSV>     (run inference), or\n"
                 "  --skip-inference --demographics <CSV>    (use precomputed CSVs)")

    REPO    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    RUN_DIR = os.path.join(REPO, "runs", args.run_name)
    if not os.path.isdir(RUN_DIR):
        ap.error(f"--run-name: run directory not found: {RUN_DIR}\n"
                 f"Train first with train_models.py --run-name {args.run_name}, "
                 "or pass an existing run (e.g. --run-name pretrained).")
    DEMO    = os.path.expanduser(args.demographics)
    FIG_DIR = os.path.join(RUN_DIR, "results", "supp_figures")
    OUTDIR  = os.path.join(RUN_DIR, "results", "supp_tables")

    if not os.path.isfile(DEMO):
        ap.error(f"--demographics: file not found: {DEMO}\n"
                 "Provide the participant-info CSV (diag + measures; clinical measures keyed subid/visit).")

    # Prediction CSVs: run inference into severity_csvs/, or use severity_csvs/precomputed/.
    if args.skip_inference:
        # Only the shipped pretrained run has a precomputed/ subdir; every other
        # run's CSVs live directly in <run-name>/severity_csvs/.
        _csvs = os.path.join(RUN_DIR, "severity_csvs")
        CSV_SRC = os.path.join(_csvs, "precomputed") if args.run_name == "pretrained" else _csvs
    else:
        import inference_models
        CSV_SRC = inference_models.run_inference(args.dataset, DEMO, RUN_DIR)

    configure(RUN_DIR, DEMO, csv_dir=CSV_SRC)
    missing = [n for n, p in RUNS.items() if not os.path.isfile(p)]
    if missing:
        ap.error(f"missing test-prediction CSVs for {', '.join(missing)} under {CSV_SRC}\n" + (
            "Restore the shipped CSVs, or run with --dataset <DIR> to regenerate them."
            if args.skip_inference else "Inference did not produce the expected CSVs."))

    os.makedirs(FIG_DIR, exist_ok=True)
    os.makedirs(OUTDIR, exist_ok=True)
    generate_supp_figures()
    generate_supp_tables()

    # Render the supplementary tables to LaTeX/PDF/PNG automatically (no separate step).
    import create_latex_tables as clt
    clt.render_supp_tables(OUTDIR)

    # View the supplementary figure + rendered supp-table images one at a time:
    # each opens in a window and closing it advances to the next.
    to_view  = [os.path.join(FIG_DIR, f"supplementary_fig{n}.png") for n in
                ("1_distributions", "2_confusion", "3_calibration")]
    to_view += [os.path.join(OUTDIR, "latex_tables", f"{n}.png") for n in
                ("supp_table1_classification", "supp_table2_convergent", "supp_table3_kinematic")]
    view_sequentially([p for p in to_view if os.path.isfile(p)])
