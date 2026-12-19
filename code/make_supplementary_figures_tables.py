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
DS_ROOT = None    # dataset root (Supp Fig 5 inference); None under --skip-inference
MODEL_DIR = None  # runs/<run-name>/models/cv_models_transformer (Supp Fig 5)

# Same nine measures as Table 2, in the same order.
MEAS = [
    ("age",         "Age (years)"),
    ("height",      "Height (m)"),
    ("weight",      "Weight (kg)"),
    ("tft_10mwrt",  "10m run time (s)"),
    ("tft_10mwt",   "10m walk time (s)"),
    ("tft_tug",     "TUG time (s)"),
    ("tft_5xsts",   "5xSTS time (s)"),
    ("brooke",      "Brooke score"),
    ("activ_logit", "ACTIVLIM Score"),
]
COLORS = {"NMD": "#d1495b", "CTL": "#64748b"}
# OOF (validation) vs held-out test colours, matching the main figures.
VALID_COLOR = "#4f6fa8"
TEST_COLOR  = "#2aa876"
# Fill for correct (diagonal) confusion-matrix cells. A neutral dark slate,
# not the NMD red (which reads as "bad") and not otherwise used in the figures.
CONFUSION_CORRECT = "#334155"

# Diagnosis palette for Supp Fig 5 — identical to Figures 3-5 (make_figures_tables.py).
DIAG_ORDER = ["CTL", "DM", "FSHD", "CMT", "DMD", "scDMD", "SMA", "BMD",
              "CM", "GNE", "LGMD", "SBMA", "ALS"]
DIAG_PALETTE = {"CTL": "#64748b", "DM": "#3391ff", "FSHD": "#19cc9b",
    "CMT": "#ffb400", "DMD": "#f547d5", "SMA": "#7247b8",
    "BMD": "#ff746C", "CM": "#85b4b7", "GNE": "#cc8770", "ALS": "#808000",
    "scDMD": "#e377c2", "LGMD": "#2ca02c", "SBMA": "#8c564b"}
ACT_LABELS = {"10mwrt": "10m run", "10mwt": "10m walk", "arm_rom": "Arm ROM",
    "brooke": "Brooke", "curls": "Curls", "jump": "Jump", "toe_stand": "Toe stand",
    "tug_line": "TUG line", "tug_cone": "TUG", "5xsts": "5xSTS"}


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


# Two-stage (hierarchical) cluster bootstrap. Stage 1 draws participants with
# replacement; stage 2 resamples each drawn participant's visits with
# replacement to that participant's own visit count, adding the within-
# participant (visit-to-visit) variance component. A 1-visit participant
# resamples to itself and contributes no within-participant variance. Set to
# False for the older one-stage scheme (participants drawn, visits kept intact).
WITHIN_PARTICIPANT_RESAMPLE = True


def _cluster_boot_indices(uniq, where, rng):
    """One bootstrap index set under the (two-stage) participant cluster scheme.
    `where` maps each participant id to the array of its visit row indices."""
    pick = rng.choice(uniq, size=uniq.size, replace=True)
    if not WITHIN_PARTICIPANT_RESAMPLE:
        return np.concatenate([where[u] for u in pick])
    parts = [where[u] if where[u].size == 1
             else rng.choice(where[u], size=where[u].size, replace=True)
             for u in pick]
    return np.concatenate(parts)


def _cluster_boot_ci(y, p, ids, keys, thr=None, n_boot=5000, seed=17):
    """Participant-clustered 95% bootstrap CIs for the _op_metrics in `keys`
    (printed for the caption; the figure itself shows point estimates)."""
    thr = THR if thr is None else thr
    ids = np.asarray(ids); uniq = np.unique(ids)
    where = {u: np.flatnonzero(ids == u) for u in uniq}
    rng = np.random.default_rng(seed); acc = {k: [] for k in keys}
    for _ in range(n_boot):
        idx = _cluster_boot_indices(uniq, where, rng); m = _op_metrics(y[idx], p[idx], thr)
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
        # diagonal (correct) cells filled a single uniform red; off-diagonal (errors) light grey
        cells = {(0, 0): ("TN", CONFUSION_CORRECT), (0, 1): ("FP", None),
                 (1, 0): ("FN", None),              (1, 1): ("TP", CONFUSION_CORRECT)}
        for (i, j), (key, color) in cells.items():
            v = m[key]
            if color:
                fc = color; alpha = 1.0; tcol = "white"
            else:
                fc = "0.90"; alpha = 1.0; tcol = "0.45"
            ax.add_patch(Rectangle((j, 1 - i), 1, 1, facecolor=fc, alpha=alpha,
                                   edgecolor="white", lw=2.5))
            ax.text(j + 0.5, 1 - i + 0.5, f"{v}", ha="center", va="center",
                    fontsize=21, fontweight="bold", color=tcol)
        # sens/spec to the right of the rows, NPV/PPV beneath the columns
        margins = dict(sens=("Sensitivity", 2.12, 0.5), spec=("Specificity", 2.12, 1.5),
                       npv=("NPV", 0.5, -0.34), ppv=("PPV", 1.5, -0.34))
        for k, (mlab, mx, my) in margins.items():
            ax.text(mx, my, f"{mlab}\n{m[k]:.2f}", ha=("left" if mx > 2 else "center"),
                    va="center", fontsize=9.5, color="0.3", linespacing=1.3)
        # Predicted-class column headers ABOVE the matrix (adjacent, not past NPV/PPV)
        ax.text(0.5, 2.16, "CTL", ha="center", va="center", fontsize=10, color="0.25")
        ax.text(1.5, 2.16, "NMD", ha="center", va="center", fontsize=10, color="0.25")
        ax.text(1.0, 2.54, "Predicted", ha="center", va="center", fontsize=11, color="0.2")
        # Actual-class row headers on the left; "Actual" centered on the matrix
        ax.text(-0.14, 1.5, "CTL", rotation=90, ha="center", va="center", fontsize=10, color="0.25")
        ax.text(-0.14, 0.5, "NMD", rotation=90, ha="center", va="center", fontsize=10, color="0.25")
        ax.text(-0.52, 1.0, "Actual", rotation=90, ha="center", va="center", fontsize=11, color="0.2")
        ax.set_xlim(-0.75, 3.05); ax.set_ylim(-0.90, 2.90); ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        # centre the title over the matrix (data x=1.0), matching the "Predicted"
        # header, rather than over the wider axes box (which holds the right-side
        # Sensitivity/Specificity labels and so shifts the box centre rightward).
        _title_x = (1.0 - ax.get_xlim()[0]) / (ax.get_xlim()[1] - ax.get_xlim()[0])
        ax.set_title(name, fontsize=12, color="0.2", pad=14, x=_title_x)
        _panel_label(ax, lab, x=0.0, y=1.02)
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


def _activity_stability_csv():
    """Path of the cached leave-one-activity-out predictions, placed alongside the
    transformer test CSV (…/activity_stability_transformer_<run>.csv). Shipped in
    the pretrained precomputed/ dir so Supp Fig 5 builds under --skip-inference."""
    return RUNS["Transformer"].replace("test_severity_transformer",
                                       "activity_stability_transformer")


def _compute_activity_stability():
    """Run the deployed five-model ensemble on the held-out test set and return a
    DataFrame with ONE ROW PER (visit, non-empty proper activity subset): subid,
    visit, true_label, n_total, subset_size, p_full (deployed score from all
    activities), p_sub (score from that subset). Every subset is enumerated — at
    most 2^n-2 per visit, n<=10 — which is exact and inexpensive because, with mean
    pooling before a LINEAR head, a subset's logit is just the mean of its
    per-activity logit contributions (c_i = w . z_i): logit(S)=mean_{i in S} c_i + b.
    Needs DS_ROOT and the trained fold models."""
    import sys as _sys, itertools, torch
    code_dir = os.path.dirname(os.path.abspath(__file__))
    if code_dir not in _sys.path:
        _sys.path.insert(0, code_dir)
    import train_models as T
    from dataset import build_task_vocab, collate_visits
    T.DS_ROOT, T.DEMO_CSV, T.MODEL_VARIANT = DS_ROOT, DEMO, "base"
    DEV = T.DEVICE

    samples = T.load_samples()
    demo    = pd.read_csv(DEMO)
    _, test = T.split_test(samples, demo)
    vocab   = build_task_vocab(test); id2name = {v: k for k, v in vocab.items()}
    norm    = torch.load(os.path.join(MODEL_DIR, "normalizer_fold1.pt"), weights_only=False)
    ds      = T.UEAwareVisitDataset(test, task_vocab=vocab, normalize=norm)

    models = []
    for f in range(1, 6):
        m = T.create_model().to(DEV)
        m.load_state_dict(torch.load(
            os.path.join(MODEL_DIR, f"visit_transformer_cv_fold{f}.pt"), map_location=DEV))
        m.eval(); models.append(m)

    @torch.no_grad()
    def per_activity_logits(item):
        """[F, n] array c[f, i] = w_f . z_{f,i}, and bias vector [F]."""
        X, M, *_ = collate_visits([item]); X, M = X.to(DEV), M.to(DEV)
        C, bvec = [], []
        for m in models:
            z = m._encode_tasks(X, M)                      # [n, d]
            w = m.cls_head.weight.detach().reshape(-1)     # [d]
            C.append((z @ w).cpu().numpy())                # [n]
            bvec.append(float(m.cls_head.bias.detach().reshape(-1)[0]))
        return np.stack(C), np.asarray(bvec)               # [F,n], [F]

    EXCLUDE = {"tug_line"}   # performed by too few visits to be informative; omitted throughout
    rows = []
    for i in range(len(ds)):
        item = ds[i]
        names_all = [id2name[int(t)] for t in item["task_ids_int"].tolist()]
        keep = [j for j, nm in enumerate(names_all) if nm not in EXCLUDE]
        names = [names_all[j] for j in keep]
        n = len(names)
        if n < 2:
            continue
        Cfull, bvec = per_activity_logits(item)
        C = Cfull[:, keep]                                 # restrict to kept activities
        sub = lambda S: float(np.mean(1.0 / (1.0 + np.exp(-(C[:, S].mean(axis=1) + bvec)))))
        p_full = sub(list(range(n)))
        sid, vid, y = str(item["digbi_id"]), int(item["date"]), int(item["label"])
        for s in range(1, n):                              # proper subsets, size 1..n-1
            for S in itertools.combinations(range(n), s):
                # for a single withheld activity (size n-1) record which one, so the
                # figure can show each activity's influence; "" otherwise.
                dropped = names[next(iter(set(range(n)) - set(S)))] if s == n - 1 else ""
                rows.append((sid, vid, y, n, s, p_full, sub(list(S)), dropped))
    return pd.DataFrame(rows, columns=["subid", "visit", "true_label", "n_total",
                                       "subset_size", "p_full", "p_sub", "dropped"])


def make_supp_fig5_activity_stability():
    """Stability of the deployed ensemble's predictions across activity combinations,
    in three panels. (a) Leave-one-activity-out: for each visit, the prediction with
    one activity withheld vs. with all activities, coloured by diagnosis; the dashed
    line is equality and the shaded quadrants hold cases whose predicted class
    changes. (b) Influence of each specific activity: the absolute change in
    predicted probability when that activity (and only it) is withheld, over all
    visits that performed it — which activities a combination can/can't afford to
    drop. (c) Stability vs. the number of activities withheld, aggregated over ALL
    subsets: class agreement with the full-activity prediction and the median change
    in predicted probability. Reads the cached subset predictions
    (activity_stability_transformer_<run>.csv, shipped in the pretrained precomputed/
    dir) so it builds under --skip-inference; otherwise computes and caches them.
    Summary statistics are printed for the caption."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle
    THR = 0.5

    stab = _activity_stability_csv()
    df = None
    if os.path.isfile(stab):
        tmp = pd.read_csv(stab, keep_default_na=False)
        tmp["subid"] = tmp["subid"].astype(str)
        if {"p_sub", "dropped"}.issubset(tmp.columns):
            df = tmp; print(f"  Supp Fig 5: loaded cached predictions ({os.path.basename(stab)})")
        else:
            print(f"  Supp Fig 5: cached CSV has an older schema; recomputing")
    if df is None:
        if DS_ROOT and MODEL_DIR and os.path.isdir(MODEL_DIR):
            df = _compute_activity_stability()
            try:
                df.to_csv(stab, index=False); print(f"  Supp Fig 5: cached predictions -> {stab}")
            except Exception as e:
                print(f"  [warn] Supp Fig 5: could not cache predictions: {e}")
        else:
            print(f"  [skip] Supp Fig 5: no usable cached {os.path.basename(stab)}, and no "
                  f"--dataset / fold models available to compute it")
            return

    df["k"]     = df["n_total"] - df["subset_size"]           # activities withheld
    df["absdp"] = (df["p_sub"] - df["p_full"]).abs()
    df["flip"]  = (df["p_full"] >= THR) != (df["p_sub"] >= THR)
    n_vis = df.groupby(["subid", "visit"]).ngroups

    # diagnosis colour (panels a, b)
    demo = pd.read_csv(DEMO)
    dmap = {(str(a), int(b)): str(dg) for a, b, dg in
            zip(demo["subid"], demo["visit"], demo["diag"])}
    df["diag"] = [dmap.get((str(s), int(v)), "CTL" if y == 0 else "DM")
                  for s, v, y in zip(df["subid"], df["visit"], df["true_label"])]
    def dcol(d): return DIAG_PALETTE.get(d, "0.5")
    present = [d for d in DIAG_ORDER if d in set(df.diag.unique())]
    loo = df[df.subset_size == df.n_total - 1].copy()   # exactly one activity withheld

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 9.2), dpi=200)

    # ── panel a — leave-one-activity-out: one activity withheld vs. all ──
    ax = axes[0, 0]
    ax.axhline(THR, color="0.8", lw=0.8, zorder=0); ax.axvline(THR, color="0.8", lw=0.8, zorder=0)
    ax.add_patch(Rectangle((0, THR), THR, 1 - THR, facecolor="0.92", edgecolor="none", zorder=0))
    ax.add_patch(Rectangle((THR, 0), 1 - THR, THR, facecolor="0.92", edgecolor="none", zorder=0))
    ax.plot([0, 1], [0, 1], ls="--", color="0.55", lw=1, zorder=1)
    for d in present:
        dd = loo[loo.diag == d]
        ax.scatter(dd.p_full, dd.p_sub, s=16, facecolor=dcol(d), edgecolor="white",
                   linewidth=0.3, alpha=0.85, zorder=3)
    ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.02); ax.set_aspect("equal")
    ax.set_xlabel("Predicted probability (all activities)", fontsize=11, color="0.2")
    ax.set_ylabel("Predicted probability\n(one activity removed)", fontsize=11, color="0.2")
    ax.set_title("Removing one activity", fontsize=12, color="0.2", pad=8)
    _style_axes(ax); _panel_label(ax, "a", x=-0.10, y=1.02)

    # ── panel b — influence of each specific activity (which activities matter) ──
    ax = axes[0, 1]
    # keep activities performed by enough visits (drops e.g. TUG line, n<20)
    _counts = loo.groupby("dropped").size()
    _keep = set(_counts[_counts >= 20].index)
    order = [a for a in loo.groupby("dropped").absdp.median().sort_values().index
             if a in _keep]
    bp = ax.boxplot([loo.loc[loo.dropped == k, "absdp"].values for k in order], vert=False,
                    widths=0.6, patch_artist=True, showfliers=False,
                    medianprops=dict(color="0.2", lw=1.4), whiskerprops=dict(color="0.6"),
                    capprops=dict(color="0.6"), boxprops=dict(color="0.6"))
    for patch in bp["boxes"]:
        patch.set_facecolor("0.85"); patch.set_alpha(0.6); patch.set_edgecolor("0.55")
    _rng = np.random.default_rng(0)
    for yi, k in enumerate(order, start=1):
        dk = loo[loo.dropped == k]
        ax.scatter(dk.absdp, yi + _rng.uniform(-0.17, 0.17, size=len(dk)), s=10,
                   c=[dcol(d) for d in dk.diag], alpha=0.8, edgecolor="white",
                   linewidth=0.2, zorder=3)
    ax.set_yticks(range(1, len(order) + 1))
    ax.set_yticklabels([ACT_LABELS.get(k, k) for k in order])
    ax.set_xlabel("|Δ predicted probability|\nwhen that activity is removed", fontsize=11, color="0.2")
    ax.set_title("Influence of each activity", fontsize=12, color="0.2", pad=8)
    ax.set_xlim(left=0)
    _style_axes(ax); _panel_label(ax, "b", x=-0.34, y=1.02)

    # ── panel c — stability vs. number of activities withheld (all subsets) ──
    ax = axes[1, 0]
    ks = [k for k in sorted(df.k.unique()) if k >= 1 and (df.k == k).sum() >= 15]
    agree = [100 * (1 - df.loc[df.k == k, "flip"].mean()) for k in ks]
    # one bar per number removed: the % computed over ALL subsets that remove
    # exactly that many activities (an aggregate, not one visit/participant).
    ax.bar(ks, agree, width=0.72, color="#6b7280", edgecolor="white", linewidth=0.4, zorder=3)
    ax.set_ylim(0, 100); ax.set_xticks(ks)
    ax.set_xlabel("Number of activities removed", fontsize=11, color="0.2")
    ax.set_ylabel("Combinations with the same NMD-vs-control\n"
                  "prediction as all activities (%)", fontsize=11, color="0.2")
    ax.set_title("Stability vs. activities removed", fontsize=12, color="0.2", pad=8)
    _style_axes(ax); _panel_label(ax, "c", x=-0.16, y=1.02)

    # ── 4th cell (bottom-right): dedicated legend panel, larger and roomier ──
    ax_leg = axes[1, 1]
    ax_leg.axis("off")
    handles = [Line2D([0], [0], marker="o", color="none", markerfacecolor=dcol(d),
                      markeredgecolor="white", markeredgewidth=0.5, markersize=11, label=d)
               for d in present]
    leg = ax_leg.legend(handles=handles, loc="center", ncol=1, frameon=False,
                        fontsize=13, title="Diagnosis", title_fontsize=14,
                        labelspacing=0.8, handletextpad=0.6, borderaxespad=0.0)
    leg._legend_box.align = "left"
    fig.tight_layout(w_pad=2.5, h_pad=2.5)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG_DIR, f"supplementary_fig5_activity_stability.{ext}"),
                    dpi=200, bbox_inches="tight")
    print("saved", os.path.join(FIG_DIR, "supplementary_fig5_activity_stability.png"))
    print(f"  [Supp Fig 5] {len(df)} activity subsets across {n_vis} visits")
    for kk in (1, 2, 3):
        g = df[df.k == kk]
        if len(g):
            r = np.corrcoef(g.p_full, g.p_sub)[0, 1]
            print(f"  [Supp Fig 5] withhold {kk}: agreement={100*(1-g.flip.mean()):.1f}%  "
                  f"median|dp|={g.absdp.median():.3f}  r(full,subset)={r:.3f}  (n={len(g)})")
    plt.close(fig)


def _activity_scores_csv():
    """Path of the cached per-activity scores, alongside the transformer test CSV
    (…/activity_scores_transformer_<run>.csv). Shipped in the pretrained
    precomputed/ dir so Supplementary Tables 4 & 5 build under --skip-inference.
    (These per-activity scores back Supplementary Tables 4 & 5; the earlier
    per-activity figure was dropped and its content now lives in those tables.)"""
    return RUNS["Transformer"].replace("test_severity_transformer",
                                       "activity_scores_transformer")


def _compute_activity_scores():
    """Run the deployed five-model ensemble on the held-out test set and return a
    DataFrame of per-activity scores — one row per (visit, activity): subid, visit,
    true_label, activity, p_activity (score from that activity alone), p_full (the
    deployed visit score from all activities). Needs DS_ROOT + the fold models.
    Exact, because the model mean-pools the per-activity embeddings before a linear
    head, so a single activity's score is that head applied to its embedding."""
    import sys as _sys, torch
    code_dir = os.path.dirname(os.path.abspath(__file__))
    if code_dir not in _sys.path:
        _sys.path.insert(0, code_dir)
    import train_models as T
    from dataset import build_task_vocab, collate_visits
    T.DS_ROOT, T.DEMO_CSV, T.MODEL_VARIANT = DS_ROOT, DEMO, "base"
    DEV = T.DEVICE

    samples = T.load_samples()
    demo    = pd.read_csv(DEMO)
    _, test = T.split_test(samples, demo)
    vocab   = build_task_vocab(test); id2name = {v: k for k, v in vocab.items()}
    norm    = torch.load(os.path.join(MODEL_DIR, "normalizer_fold1.pt"), weights_only=False)
    ds      = T.UEAwareVisitDataset(test, task_vocab=vocab, normalize=norm)

    models = []
    for f in range(1, 6):
        m = T.create_model().to(DEV)
        m.load_state_dict(torch.load(
            os.path.join(MODEL_DIR, f"visit_transformer_cv_fold{f}.pt"), map_location=DEV))
        m.eval(); models.append(m)

    @torch.no_grad()
    def z_per_fold(item):
        X, M, *_ = collate_visits([item]); X, M = X.to(DEV), M.to(DEV)
        out = []
        for m in models:
            z = m._encode_tasks(X, M)
            w = m.cls_head.weight.detach().reshape(-1)
            b = float(m.cls_head.bias.detach().reshape(-1)[0])
            out.append((z, w, b))
        return out

    def ens_prob(zwb, idx):
        # ensemble over folds of sigmoid(mean over the selected activities' logits);
        # idx = all activities -> the deployed visit score; idx = [a] -> activity a.
        ps = []
        for z, w, b in zwb:
            zbar = z[idx].mean(0)
            ps.append(1.0 / (1.0 + np.exp(-float((w * zbar).sum().item() + b))))
        return float(np.mean(ps))

    rows = []
    for i in range(len(ds)):
        item  = ds[i]
        names = [id2name[int(t)] for t in item["task_ids_int"].tolist()]
        y, n = int(item["label"]), len(names)
        if n < 1:
            continue
        zwb = z_per_fold(item)
        p_full = ens_prob(zwb, list(range(n)))
        for a in range(n):
            rows.append(dict(subid=str(item["digbi_id"]), visit=int(item["date"]),
                             true_label=y, activity=names[a],
                             p_activity=ens_prob(zwb, [a]), p_full=p_full))
    return pd.DataFrame(rows)


def generate_supp_figures():
    print("-- Supplementary Fig 1: measure distribution histograms --")
    make_supp_fig1_distributions()
    print("-- Supplementary Fig 2: confusion matrices / operating-point metrics --")
    make_supp_fig2_confusion()
    print("-- Supplementary Fig 3: probability calibration --")
    make_supp_fig3_calibration()
    print("-- Supplementary Fig 5: activity-combination stability --")
    make_supp_fig5_activity_stability()
    # (Per-activity functional indicators are now Supplementary Tables 4 & 5.)



# ══════════════════════════════════════════════════════════════════════════════
#  SUPPLEMENTARY TABLES (Transformer vs SVM vs MLP + kinematic parameters)
# ══════════════════════════════════════════════════════════════════════════════

OUTDIR = None   # runs/<run-name>/results/supp_tables (set in __main__)

MODELS = ["Transformer", "SVM", "MLP", "Transformer+PE"]
# The models actually available for a run (those whose test CSV was found), in
# MODELS order; set by load_all(). "Transformer+PE" is the positional-encoding
# ablation and is included only when its test CSV is present, so runs without it
# still produce the three-model table.
ACTIVE_MODELS = list(MODELS)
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
# The 10 m walk/run are expressed as SPEED (m/s = 10 / time), matching the main-text
# figures (speed = 10 / timed-test seconds; higher speed = better function). Speed is
# a strictly decreasing transform of time, so the natural-sign Spearman ρ is exactly
# the negation of the time-based ρ. flip=True aligns a measure so that higher ->
# worse function (ACTIVLIM and the speeds), used only by the sign-aligned Table 2;
# the natural-sign tables (5-7) ignore flip and report the raw (signed) ρ.
CLINICAL = [
    ("activ_logit",  "ACTIVLIM",       True),
    ("tft_tug",      "TUG time (s)",   False),
    ("tft_5xsts",    "5xSTS time (s)", False),
    ("tft_10mws",    "10m walk speed (m/s)", True),
    ("tft_10mrs",    "10m run speed (m/s)",  True),
]


def _add_speed_cols(rc):
    """Add 10 m walk/run SPEED columns (m/s = 10 / time) to a participant-info frame,
    so the clinical measures can be expressed as speed (as in the main-text figures)
    rather than time. Non-positive/NaN times yield NaN speed."""
    for tcol, scol in (("tft_10mwt", "tft_10mws"), ("tft_10mwrt", "tft_10mrs")):
        if tcol in rc.columns:
            t = pd.to_numeric(rc[tcol], errors="coerce")
            rc[scol] = np.where(t > 0, 10.0 / t, np.nan)
    return rc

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
        "Transformer":    os.path.join(csvs, f"test_severity_transformer_{run_name}.csv"),
        "SVM":            os.path.join(csvs, f"test_severity_svm_{run_name}.csv"),
        "MLP":            os.path.join(csvs, f"test_severity_mlp_{run_name}.csv"),
        # Positional-encoding ablation (VisitTransformerPE); only included if present.
        "Transformer+PE": os.path.join(csvs, f"test_severity_transformer_pe_{run_name}.csv"),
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
            idx = _cluster_boot_indices(uniq, where, rng)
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
    # Order shared visits by the reference (Transformer) model's CSV order rather than
    # sorting, so the bootstrap draws match the main-text Fig 2 computation (same visits,
    # same order, same seed -> identical CIs). Falls back to the first model if needed.
    ref_name = "Transformer" if "Transformer" in dfs else list(dfs)[0]
    common = [k for k in map(tuple, dfs[ref_name][key].values) if k in common]
    print(f"Shared test visits across {len(dfs)} models: {len(common)}")
    aligned = {}
    order = pd.DataFrame(common, columns=key)
    for name, d in dfs.items():
        aligned[name] = order.merge(d, on=key, how="left").reset_index(drop=True)
    ref = aligned[list(aligned)[0]]
    y   = ref["true_label"].astype(int).to_numpy()
    ids = ref["subid"].to_numpy()
    global ACTIVE_MODELS
    ACTIVE_MODELS = [m for m in MODELS if m in aligned]
    print(f"  participants={len(np.unique(ids))}  "
          f"NMD={int((y==1).sum())} visits  CTL={int((y==0).sum())} visits")
    print(f"  models compared: {', '.join(ACTIVE_MODELS)}")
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
    ens = {n: aligned[n]["prob_disease_mean"].astype(float).to_numpy() for n in ACTIVE_MODELS}
    others = [m for m in ACTIVE_MODELS if m != "Transformer"]

    # Section 1 — ensemble metric per model, with a 95% bootstrap CI over visits
    secA = []
    for m in ["AUROC", "AUPRC", "bACC"]:
        row = []
        for name in ACTIVE_MODELS:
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
        for name in others:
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
    _add_speed_cols(rc)
    clinical = CLINICAL

    sev = {n: aligned[n][["subid", "visit", "logit_severity_mean"]].merge(
              rc, on=["subid", "visit"], how="left") for n in ACTIVE_MODELS}
    others = [m for m in ACTIVE_MODELS if m != "Transformer"]

    # The four timed function tests use the SAME listwise-complete sample as the
    # main-text Fig 5 (visits with all four tests present), so the transformer column
    # matches Fig 5. ACTIVLIM keeps its own sample (matching Fig 4).
    TFT_COLS = [c for c in ("tft_tug", "tft_5xsts", "tft_10mws", "tft_10mrs")
                if c in sev["Transformer"].columns]
    lw_mask = sev["Transformer"][TFT_COLS].notna().all(axis=1).to_numpy()

    secA, secB = [], []
    for col, label, flip in clinical:
        if col not in rc.columns:
            continue
        sgn = -1.0 if flip else 1.0
        ok = lw_mask if col in TFT_COLS else sev["Transformer"][col].notna().to_numpy()
        n = int(ok.sum())

        rowA = []
        for name in ACTIVE_MODELS:
            s = sev[name]
            r = stats.spearmanr(s.loc[ok, "logit_severity_mean"], s.loc[ok, col]).statistic
            rowA.append(f"{sgn * r:.2f}")
        secA.append((f"{label}  (n={n})", rowA))

        rowB, ids_ok = ["reference"], ids[ok]
        for name in others:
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


def save_comparison_csv(sections, out_path, columns=None):
    """Two-section comparison table -> CSV. Columns default to the compared models
    (ACTIVE_MODELS); pass `columns` for a different column set (e.g. per-activity
    tables, where columns are 'All activities' + each activity)."""
    cols = ACTIVE_MODELS if columns is None else columns
    csv_rows = []
    for sec_title, rows in sections:
        for label, vals in rows:
            csv_rows.append([sec_title, label] + list(vals))
    pd.DataFrame(csv_rows, columns=["Section", "Measure"] + cols).to_csv(
        out_path, index=False)
    print("saved", out_path)


# ══════════════════════════════════════════════════════════════════════════════
#  Supp. Tables 4 & 5 — per-activity breakdown (columns = activities)
# ══════════════════════════════════════════════════════════════════════════════

def _load_activity_cache():
    """Per-activity scores (subid, visit, true_label, activity, p_activity, p_full)
    for the held-out test set — from the shipped cache, else computed from the fold
    models. TUG line is excluded (sparse), as in the per-activity figure. Returns
    None if neither the cache nor the dataset/models are available."""
    sc = _activity_scores_csv()
    if os.path.isfile(sc):
        c = pd.read_csv(sc)
    elif DS_ROOT and MODEL_DIR and os.path.isdir(MODEL_DIR):
        c = _compute_activity_scores()
        try:
            c.to_csv(sc, index=False)
        except Exception:
            pass
    else:
        return None
    c["subid"] = c["subid"].astype(str).str.strip()
    c["visit"] = c["visit"].astype(int)
    return c[c["activity"] != "tug_line"].copy()


def _task_order(cache):
    """Activities ordered by descending standalone AUROC (shared by both tables)."""
    rows = []
    for t, g in cache.groupby("activity"):
        yy = g["true_label"].astype(int).to_numpy()
        if np.unique(yy).size > 1:
            rows.append((t, roc_auc_score(yy, g["p_activity"].astype(float).to_numpy())))
    return [t for t, _ in sorted(rows, key=lambda r: -r[1])]


def compute_task_classification(cache):
    """Supp. Table 4: per-activity detection performance on the held-out test set,
    activities as rows (so the table is tall, not wide). The deployed all-activities
    score is the top reference row, as in Table 1. The second section gives each
    activity's difference from the all-activities score, evaluated on the visits that
    performed that activity. Columns are the metrics AUROC, AUPRC, bACC."""
    tasks = _task_order(cache)
    cols  = ["AUROC", "AUPRC", "bACC"]
    vis   = cache.drop_duplicates(["subid", "visit"])
    yv, pv, idv = (vis["true_label"].astype(int).to_numpy(),
                   vis["p_full"].astype(float).to_numpy(), vis["subid"].to_numpy())

    def cell(y, p, ids, m):
        def f(idx, y=y, p=p, m=m):
            yy = y[idx]
            return _metric(m, yy, p[idx]) if np.unique(yy).size > 1 else None
        d, lo, hi, _ = clustered_paired_boot(f, ids)
        return f"{d:.2f} [{lo:.2f}, {hi:.2f}]"

    def dcell(y, pt, pf, ids, m):
        def f(idx, y=y, pt=pt, pf=pf, m=m):
            yy = y[idx]
            if np.unique(yy).size < 2:
                return None
            return _metric(m, yy, pt[idx]) - _metric(m, yy, pf[idx])
        d, lo, hi, _ = clustered_paired_boot(f, ids)
        star = "*" if lo * hi > 0 else ""
        return f"{d:+.2f} [{lo:+.2f}, {hi:+.2f}]{star}"

    secA = [(f"All activities  (n={len(vis)})", [cell(yv, pv, idv, m) for m in cols])]
    secB = [("All activities", ["reference"] * len(cols))]
    for t in tasks:
        g = cache[cache.activity == t]
        yt, pt, pf, idt = (g["true_label"].astype(int).to_numpy(),
                           g["p_activity"].astype(float).to_numpy(),
                           g["p_full"].astype(float).to_numpy(), g["subid"].to_numpy())
        lab = ACT_LABELS.get(t, t)
        secA.append((f"{lab}  (n={len(g)})", [cell(yt, pt, idt, m) for m in cols]))
        secB.append((lab, [dcell(yt, pt, pf, idt, m) for m in cols]))

    return [("Held-out test performance  [95% CI]", secA),
            ("Difference vs all activities  [95% CI]", secB)], cols


def compute_task_convergent(cache):
    """Supp. Table 5: Spearman correlation (natural sign — ACTIVLIM negative, timed
    tests positive, as in the main-text figures) between each activity's score and
    the clinical functional measures. Activities are rows (tall, not wide); the
    all-activities score is the top reference row and the measures are the columns.
    Per-activity correlations use the visits in which that activity was performed."""
    rc = pd.read_csv(REDCAP_CSV)
    rc["subid"] = rc["subid"].astype(str).str.strip(); rc["visit"] = rc["visit"].astype(int)
    _add_speed_cols(rc)
    clin  = [(c, l, fl) for c, l, fl in CLINICAL if c in rc.columns]
    tasks = _task_order(cache)
    cols  = [l for _, l, _ in clin]
    merged = cache.merge(rc[["subid", "visit"] + [c for c, _, _ in clin]],
                         on=["subid", "visit"], how="left")

    def rho(frame, xcol, col):
        s = frame[[xcol, col]].dropna()
        return (stats.spearmanr(s[xcol], s[col]).statistic
                if s[col].nunique() >= 3 and len(s) >= 5 else np.nan)

    def fmt(v):
        return f"{v:.2f}" if not np.isnan(v) else "—"

    # The all-activities reference row is the deployed severity-score correlations
    # (natural sign), taken from the same samples as Supp. Table 2 and Fig 4-5 rather than
    # recomputed on the activity cache, so it matches the headline numbers. ACTIVLIM uses
    # its own sample and the four timed tests use the listwise-complete Fig 5 sample.
    dep = pd.read_csv(RUNS["Transformer"])
    dep["subid"] = dep["subid"].astype(str).str.strip(); dep["visit"] = dep["visit"].astype(int)
    dep = dep.merge(rc[["subid", "visit"] + [c for c, _, _ in clin]],
                    on=["subid", "visit"], how="left")
    TFT = [c for c in ("tft_tug", "tft_5xsts", "tft_10mws", "tft_10mrs") if c in dep.columns]
    lw  = dep[TFT].notna().all(axis=1).to_numpy() if TFT else np.ones(len(dep), bool)
    def dep_rho(col):
        ok = lw if col in TFT else dep[col].notna().to_numpy()
        return rho(dep.loc[ok], "logit_severity_mean", col)

    secA = [("All activities", [fmt(dep_rho(col)) for col, _, _ in clin])]
    for t in tasks:
        g = merged[merged.activity == t]
        secA.append((ACT_LABELS.get(t, t), [fmt(rho(g, "p_activity", col)) for col, _, _ in clin]))
    return [("Spearman ρ between activity score and clinical measure (natural sign)", secA)], cols


def compute_disease_only_convergent():
    """Supp. Table 6: Spearman correlation between the transformer severity score and
    each clinical measure, for all participants versus the disease-only group (controls
    removed), on the held-out test set. Natural sign (ACTIVLIM negative, timed tests
    positive). Shows that the correlations persist but attenuate when controls are
    excluded, since part of the full-sample correlation reflects disease-vs-control
    separation. Row labels give n as (all participants, disease only)."""
    d = pd.read_csv(RUNS["Transformer"])
    d["subid"] = d["subid"].astype(str).str.strip(); d["visit"] = d["visit"].astype(int)
    rc = pd.read_csv(REDCAP_CSV)
    rc["subid"] = rc["subid"].astype(str).str.strip(); rc["visit"] = rc["visit"].astype(int)
    _add_speed_cols(rc)
    m   = d.merge(rc, on=["subid", "visit"], how="left")
    dis = m[m["diag"].astype(str).str.upper().str.strip() != "CTL"]
    clin = [(c, l, fl) for c, l, fl in CLINICAL if c in rc.columns]

    def rho_ci(frame, col):
        """Spearman ρ (natural sign) with a participant-clustered 95% CI; an asterisk
        marks a CI that excludes zero. Returns (formatted cell, n) or ('—', n)."""
        s = frame[["logit_severity_mean", col, "subid"]].dropna()
        if s[col].nunique() < 3 or len(s) < 5:
            return "—", len(s)
        x   = s["logit_severity_mean"].to_numpy()
        yv  = s[col].to_numpy()
        ids = s["subid"].to_numpy()
        def f(idx):
            if np.unique(yv[idx]).size < 3:
                return None
            return stats.spearmanr(x[idx], yv[idx]).statistic
        p, lo, hi, _ = clustered_paired_boot(f, ids)
        star = "*" if (np.isfinite(lo) and np.isfinite(hi) and lo * hi > 0) else ""
        return f"{p:.2f} [{lo:.2f}, {hi:.2f}]{star}", len(s)

    secA = []
    for col, label, _fl in clin:
        va, na = rho_ci(m, col)
        vd, nd = rho_ci(dis, col)
        secA.append((f"{label}  (n = {na}, {nd})", [va, vd]))
    return ([("Spearman ρ between severity score and clinical measure (natural sign)", secA)],
            ["All participants", "Disease only"])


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


def make_supp_table7_site():
    """Supp. Table 7 — performance by recruitment setting (site generalization).
    Reads the de-identified visit->location CSV (visit_locations_<run>.csv) shipped
    in the run's precomputed dir, joins it to the deployed transformer predictions
    (held-out test + OOF validation) and the clinical measures, and writes
    supplementary_table7_site_generalization.csv. Skipped if the locations CSV is
    absent. Mirrors the standalone compute_supp_table7_site.py."""
    tcsv     = RUNS["Transformer"]
    csv_dir  = os.path.dirname(tcsv)
    run_name = os.path.basename(tcsv).replace("test_severity_transformer_", "").replace(".csv", "")
    loc_csv  = os.path.join(csv_dir, f"visit_locations_{run_name}.csv")
    if not os.path.isfile(loc_csv):
        print(f"\n[skip] Supp. Table 7: no visit-locations CSV ({os.path.basename(loc_csv)})")
        return

    ORDER = [("university_campus", "University campus"),
             ("conference_event",  "Conference"),
             ("clinic_visit",      "Clinic")]
    CLIN  = [("activ_logit", "ρ ACTIVLIM"), ("tft_tug", "ρ TUG time (s)"),
             ("tft_5xsts", "ρ 5xSTS time (s)"), ("tft_10mws", "ρ 10m walk speed (m/s)"),
             ("tft_10mrs", "ρ 10m run speed (m/s)")]
    MIN_RHO_N = 10

    # deployed transformer predictions: held-out test + OOF validation, by split
    test = pd.read_csv(tcsv)[["subid", "visit", "true_label", "prob_disease_mean",
                              "logit_severity_mean"]].rename(
        columns={"true_label": "y", "prob_disease_mean": "prob", "logit_severity_mean": "score"})
    test["split"] = "test"
    oof = pd.read_csv(tcsv.replace("test_severity_transformer",
                                   "oof_validation_severity_transformer"))
    oof["prob"] = 1.0 / (1.0 + np.exp(-oof["logit"]))
    oof = oof.rename(columns={"label": "y", "logit": "score"})[["subid", "visit", "y", "prob", "score"]]
    oof["split"] = "oof"
    allp = pd.concat([test, oof], ignore_index=True)
    allp["subid"] = allp["subid"].astype(str).str.strip(); allp["visit"] = allp["visit"].astype(int)

    locv = pd.read_csv(loc_csv)[["subid", "visit", "loc"]]
    locv["subid"] = locv["subid"].astype(str).str.strip(); locv["visit"] = locv["visit"].astype(int)
    m = allp.merge(locv, on=["subid", "visit"], how="left")
    demo = pd.read_csv(REDCAP_CSV); demo["subid"] = demo["subid"].astype(str).str.strip()
    demo["visit"] = demo["visit"].astype(int)
    _add_speed_cols(demo)
    clin_cols = [c for c, _ in CLIN]
    m = m.merge(demo[["subid", "visit"] + clin_cols], on=["subid", "visit"], how="left").dropna(subset=["loc"])
    print(f"\nSupp. Table 7 — performance by recruitment setting "
          f"({int(m['loc'].notna().sum())} located visits)")

    fnum = lambda v: (f"{v:.2f}" if not (v is None or (isinstance(v, float) and np.isnan(v))) else "—")

    def sens(g):
        yy = g["y"].astype(int).to_numpy(); p = g["prob"].to_numpy()
        return ((p >= .5) & (yy == 1)).sum() / max((yy == 1).sum(), 1) if (yy == 1).any() else np.nan

    def rho_cell(dis, col):
        s = dis[["score", col]].dropna(); n = len(s)
        if s[col].nunique() < 3 or n < MIN_RHO_N:
            return "—"
        r = stats.spearmanr(s["score"], s[col]).statistic
        return f"${r:.2f}\\;(n={n})$"

    per = {}
    for key, _lab in ORDER:
        g  = m[m["loc"] == key]; gt, go = g[g["split"] == "test"], g[g["split"] == "oof"]
        yt, yo = gt["y"].astype(int), go["y"].astype(int); diso = go[go["y"] == 1]
        per[key] = dict(nt=f"{int((yt==1).sum())} / {int((yt==0).sum())}",
                        no=f"{int((yo==1).sum())} / {int((yo==0).sum())}",
                        st=fnum(sens(gt)), so=fnum(sens(go)),
                        rho={c: rho_cell(diso, c) for c, _ in CLIN})
    sec = "Performance by recruitment setting"; order = [k for k, _ in ORDER]
    rows = [[sec, "Disease / control visits (test)"]        + [per[k]["nt"] for k in order],
            [sec, "Disease / control visits (out-of-fold)"] + [per[k]["no"] for k in order],
            [sec, "Sensitivity, held-out test set"]         + [per[k]["st"] for k in order],
            [sec, "Sensitivity, out-of-fold validation"]    + [per[k]["so"] for k in order]]
    for c, lab in CLIN:
        rows.append([sec, lab] + [per[k]["rho"][c] for k in order])
    out_path = os.path.join(OUTDIR, "supplementary_table7_site_generalization.csv")
    pd.DataFrame(rows, columns=["Section", "Metric"] + [lab for _, lab in ORDER]).to_csv(
        out_path, index=False)
    print("saved", out_path)


def make_supp_table8_fold_metrics():
    """Supplementary Table 8 — per-fold transformer detection performance. Two stacked
    sections: the per-fold out-of-fold (OOF) validation metrics with their mean ± SD
    across the five folds, then the held-out-test metrics per fold model with their
    mean ± SD across the five fold models. AUROC/AUPRC/bACC only (bACC at THR).
    Sensitivity/specificity live in the confusion-matrix figure (Supp. Fig. 2) and the
    95% CIs in Figure 2, so neither is repeated here. Built here (not in
    make_figures_tables.py) so the whole supplement comes from one script. Reads the
    pooled OOF CSV grouped by fold and the per-fold test columns (prob_disease_f<k>),
    both shipped in precomputed/, so it also runs under --skip-inference."""
    tbl_metrics = ["AUROC", "AUPRC", "bACC"]

    def _fold_metrics(y, p):
        y = np.asarray(y).astype(int); p = np.asarray(p).astype(float)
        multi = len(np.unique(y)) > 1
        return {"AUROC": roc_auc_score(y, p) if multi else np.nan,
                "AUPRC": average_precision_score(y, p) if multi else np.nan,
                "bACC":  balanced_accuracy_score(y, (p >= THR).astype(int))}

    # OOF: per-fold validation predictions from the pooled OOF CSV (fold column).
    oof = _load_oof_transformer()
    if oof is None:
        print("  [skip] Supp. Table 8: OOF CSV not found")
        return
    y_oof, p_oof, fold_oof, _ = oof
    val_df = pd.DataFrame([{"fold": int(f),
                            **_fold_metrics(y_oof[fold_oof == f], p_oof[fold_oof == f])}
                           for f in sorted(np.unique(fold_oof))])

    # Held-out test: per-fold model predictions (prob_disease_f<k>) in the test CSV.
    d = pd.read_csv(RUNS["Transformer"])
    y_test    = d["true_label"].astype(int).to_numpy()
    fold_cols = sorted((c for c in d.columns if c.startswith("prob_disease_f")),
                       key=lambda c: int(c.split("_f")[-1]))
    test_df = pd.DataFrame([{"fold": int(c.split("_f")[-1]),
                             **_fold_metrics(y_test, d[c].astype(float).to_numpy())}
                            for c in fold_cols])

    rows = []
    for _, r in val_df.sort_values("fold").iterrows():
        rows.append({"Split": f"OOF fold {int(r['fold'])}",
                     **{m: f"{r[m]:.2f}" for m in tbl_metrics}})
    rows.append({"Split": "OOF mean ± SD",
                 **{m: f"{val_df[m].mean():.2f} ± {val_df[m].std():.2f}" for m in tbl_metrics}})
    for _, r in test_df.sort_values("fold").iterrows():
        rows.append({"Split": f"Held-out test fold {int(r['fold'])}",
                     **{m: f"{r[m]:.2f}" for m in tbl_metrics}})
    rows.append({"Split": "Held-out test mean ± SD",
                 **{m: f"{test_df[m].mean():.2f} ± {test_df[m].std():.2f}" for m in tbl_metrics}})

    out = pd.DataFrame(rows)[["Split"] + tbl_metrics]
    out_path = os.path.join(OUTDIR, "supp_table8_per_fold_detection.csv")
    out.to_csv(out_path, index=False)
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

    # Supp. Tables 4 & 5 — per-activity breakdown (columns = activities).
    cache = _load_activity_cache()
    if cache is None:
        print("\n[skip] Supp. Tables 4 & 5: no per-activity cache and no --dataset/models")
    else:
        print("\nSupp. Table 4 — classification by activity")
        sec4, cols4 = compute_task_classification(cache)
        save_comparison_csv(sec4, os.path.join(
            OUTDIR, "supplementary_table4_activity_classification.csv"), columns=cols4)
        print("\nSupp. Table 5 — convergent validity by activity")
        sec5, cols5 = compute_task_convergent(cache)
        save_comparison_csv(sec5, os.path.join(
            OUTDIR, "supplementary_table5_activity_convergent_validity.csv"), columns=cols5)

    print("\nSupp. Table 6 — convergent validity: all participants vs disease only")
    sec6, cols6 = compute_disease_only_convergent()
    save_comparison_csv(sec6, os.path.join(
        OUTDIR, "supplementary_table6_disease_only_convergent.csv"), columns=cols6)

    # Supp. Table 7 — performance by recruitment setting (needs the locations CSV).
    make_supp_table7_site()

    print("\nSupp. Table 8 — per-fold transformer detection performance")
    make_supp_table8_fold_metrics()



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
    # Supp Fig 5 (activity-combination stability) runs the deployed fold models on
    # the dataset, so it needs --dataset and the trained transformer checkpoints.
    DS_ROOT   = os.path.expanduser(args.dataset) if args.dataset else None
    MODEL_DIR = os.path.join(RUN_DIR, "models", "cv_models_transformer")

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
    clt.render_fold_metrics(OUTDIR)   # Supplementary Table 8

    # View the supplementary figure + rendered supp-table images one at a time:
    # each opens in a window and closing it advances to the next.
    to_view  = [os.path.join(FIG_DIR, f"supplementary_fig{n}.png") for n in
                ("1_distributions", "2_confusion", "3_calibration", "5_activity_stability")]
    to_view += [os.path.join(OUTDIR, "latex_tables", f"{n}.png") for n in
                ("supp_table1_classification", "supp_table2_convergent", "supp_table3_kinematic",
                 "supp_table4_activity_classification", "supp_table5_activity_convergent",
                 "supp_table6_disease_only", "supp_table7_site_generalization",
                 "supp_table8_per_fold_detection")]
    view_sequentially([p for p in to_view if os.path.isfile(p)])
