"""Summaries, tables and figures from the saved replicates.

    python analysis.py            # full run  -> tables/, figures/
    python analysis.py --pilot    # pilot     -> tables/pilot/, figures/pilot/

Estimand. In each cell of the design, the mean over test plants of the relative cost difference
(a mean of ratios): gap = 100 * (cost of the plan / cost of the integrated plan - 1), where
  plan gap = cost of the plan on the forecast it was made for
  real gap = cost when the plan meets the realized demand as it is (open loop)
and the share of plans that break a limit.

Standard errors. All test plants of one replicate share one trained learner, so plants are not
independent for the learners. We report the larger of (a) SD / sqrt(n) over test plants and
(b) the SD of the replicate means / sqrt(number of replicates).
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                      # noqa: E402
from matplotlib.lines import Line2D                  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SIZE_ORDER = ["small", "medium", "large"]

# ------------------------------------------------------------------ house style
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#ffffff"
COL = {"Integrated": "#2a78d6", "Integrated 1 s": "#2a78d6", "Siloed": "#eb6834",
       "RF": "#1baf7a", "NN": "#6250d6"}
MARK = {"Integrated": "o", "Integrated 1 s": "o", "Siloed": "s", "RF": "^", "NN": "D"}
LS = {"repaired": (0, (4, 2)), "hybrid": "-", "raw": ":", "guided": (0, (1, 1.5)), "final": "-",
      "exact": "-", "quick": (0, (4, 2))}
LABEL = {("Integrated", "exact"): "Integrated MILP", ("Integrated 1 s", "quick"): "Integrated MILP, 1 s",
         ("Siloed", "final"): "Siloed", ("RF", "raw"): "RF raw", ("RF", "repaired"): "RF repaired",
         ("RF", "hybrid"): "RF hybrid", ("RF", "guided"): "RF guided", ("NN", "raw"): "NN raw",
         ("NN", "repaired"): "NN repaired", ("NN", "hybrid"): "NN hybrid", ("NN", "guided"): "NN guided"}


def style():
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix", "font.size": 8.5, "axes.labelsize": 8.5,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
        "axes.edgecolor": INK2, "axes.linewidth": 0.6, "axes.labelcolor": INK,
        "xtick.color": INK2, "ytick.color": INK2, "xtick.major.width": 0.6,
        "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.facecolor": SURF, "figure.facecolor": SURF, "legend.frameon": False,
        "lines.linewidth": 1.4, "lines.markersize": 4.5, "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02, "pdf.fonttype": 42,
    })


def panel_label(ax, text):
    ax.text(0.0, 1.04, text, transform=ax.transAxes, fontsize=8.5, color=INK, ha="left", va="bottom")


def handle(pol, use):
    filled = use not in ("repaired", "quick", "raw")
    return Line2D([], [], color=COL[pol], marker=MARK[pol], ls=LS[use],
                  mfc=COL[pol] if filled else SURF, mec=COL[pol], label=LABEL[(pol, use)])


def save(fig, figdir, name):
    fig.savefig(os.path.join(figdir, name + ".pdf"))
    fig.savefig(os.path.join(figdir, name + ".png"), dpi=200)
    plt.close(fig)


# ------------------------------------------------------------------ loading

def _read(pattern, fields):
    rows = []
    for path in sorted(glob.glob(pattern)):
        meta = dict(zip(fields, os.path.basename(path)[:-6].split()))
        with open(path) as f:
            for line in f:
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                rec.update(meta)
                rows.append(rec)
    return pd.DataFrame(rows)


def load(out):
    cell = ["rep", "size", "tight", "noise"]
    test = _read(os.path.join(out, "test", "*.jsonl"), cell)
    ml = _read(os.path.join(out, "ml", "*.jsonl"), cell + ["ntag", "ktag"])
    labels = _read(os.path.join(out, "labels", "*.jsonl"), cell)
    extra = _read(os.path.join(out, "extra", "*.jsonl"), cell)
    if len(ml):
        ml["kind"] = ml["kind"].map({"rf": "RF", "mlp": "NN"})
    return test, ml, labels, extra


KEY = ["rep", "size", "tight", "noise", "i", "shift"]


def long_table(test, ml, extra):
    """One row per (test plant, decision maker, use)."""
    t = test.copy()
    if len(extra):
        t = t.merge(extra, on=KEY, how="left")
    else:
        for c in ("quick_plan", "quick_real", "quick_infeasible", "quick_sec", "quick_gap", "hind_real"):
            t[c] = np.nan
    base = {k: t[k] for k in KEY}
    hind = t["hind_real"]

    def block(policy, use, plan, real, inf, sec, n_train=np.nan, extra_cols=None):
        d = pd.DataFrame({**base, "policy": policy, "use": use, "n_train": n_train,
                          "plan_gap": 100 * (plan / t.int_plan - 1), "real_gap": 100 * (real / t.int_real - 1),
                          "hind_gap": 100 * (real / hind - 1), "infeasible": inf, "sec": sec})
        return d

    rows = [block("Integrated", "exact", t.int_plan, t.int_real, t.int_infeasible, t.int_sec),
            block("Integrated 1 s", "quick", t.quick_plan, t.quick_real, t.quick_infeasible, t.quick_sec),
            block("Siloed", "final", t.silo_plan, t.silo_real, t.hand_infeasible, t.silo_sec)]
    if len(ml):
        m = ml.merge(t[KEY + ["int_plan", "int_real", "hind_real"]], on=KEY, how="inner")
        rows.append(pd.DataFrame({**{k: m[k] for k in KEY}, "policy": m["kind"], "use": m["use"],
                                  "n_train": m["n_train"],
                                  "plan_gap": 100 * (m["plan"] / m.int_plan - 1),
                                  "real_gap": 100 * (m["real"] / m.int_real - 1),
                                  "hind_gap": 100 * (m["real"] / m.hind_real - 1),
                                  "infeasible": m["infeasible"], "sec": m["sec"],
                                  "train_sec": m["train_sec"], "tau": m["tau"]}))
    df = pd.concat(rows, ignore_index=True)
    df["size"] = pd.Categorical(df["size"], SIZE_ORDER, ordered=True)
    return df


def est(d, col, scale=1.0):
    """Mean and conservative SE (see module docstring)."""
    d = d[[col, "rep"]].dropna()
    if len(d) < 2:
        return np.nan, np.nan
    x = scale * d[col].astype(float)
    se_i = x.std(ddof=1) / np.sqrt(len(x))
    reps = (scale * d.groupby("rep")[col].mean())
    se_r = reps.std(ddof=1) / np.sqrt(len(reps)) if len(reps) > 1 else 0.0
    return x.mean(), max(se_i, se_r)


def fmt(m, s, d=1):
    return f"{m:.{d}f} ({s:.{d}f})" if np.isfinite(m) else "--"


def pick(df, pol, use, nmax=None, **cond):
    d = df[(df.policy == pol) & (df.use == use)]
    if pol in ("RF", "NN") and nmax is not None:
        d = d[d.n_train == nmax]
    for k, v in cond.items():
        d = d[d[k] == v]
    return d


def write_tex(path, header, rows, colspec):
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"\\begin{{tabular}}{{{colspec}}}\n\\toprule\n{header}\\\\\n\\midrule\n")
        for r in rows:
            f.write(" & ".join(r) + " \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")


# ------------------------------------------------------------------ tables

ARMS = [("Integrated", "exact"), ("Integrated 1 s", "quick"), ("Siloed", "final"),
        ("RF", "raw"), ("RF", "repaired"), ("RF", "hybrid"), ("RF", "guided"),
        ("NN", "raw"), ("NN", "repaired"), ("NN", "hybrid"), ("NN", "guided")]


def tex_tables(test, df, labels, nmax, tab):
    # Table: the integrated model
    rows = []
    for size in SIZE_ORDER:
        t = test[test["size"] == size]
        if not len(t):
            continue
        rows.append([size.capitalize(), f"{int(t.n_vars.iloc[0]):,}", f"{int(t.n_int.iloc[0]):,}",
                     f"{int(t.n_rows.iloc[0]):,}", fmt(*est(t, "int_sec"), 2),
                     fmt(*est(t, "int_gap", 100), 2), f"{100 * (t.int_status != 'Optimal').mean():.0f}"])
    write_tex(os.path.join(tab, "milp size.tex"),
              "Size & Variables & Binary & Constraints & Seconds & Proven gap (\\%) & Stopped at 20 s (\\%)",
              rows, "lrrrrrr")

    # Table: main results, test plants like the training plants (no shift), largest training set
    rows = []
    ns = df[df["shift"] == False]
    for pol, use in ARMS:
        r = [LABEL[(pol, use)]]
        for size in SIZE_ORDER:
            d = pick(ns, pol, use, nmax, size=size)
            if not len(d) or d.plan_gap.isna().all():
                r += ["--"] * 3
                continue
            inf = fmt(*est(d, "infeasible", 100), 0)
            gap = "--" if use == "raw" else ("0" if use == "exact" else fmt(*est(d, "plan_gap")))
            sec = d.sec.mean()
            r += [inf, gap, f"{sec:.3f}" if sec < 0.1 else f"{sec:.1f}"]
        rows.append(r)
    write_tex(os.path.join(tab, "main results.tex"),
              " & \\multicolumn{3}{c}{Small ($4\\times6$)} & \\multicolumn{3}{c}{Medium ($10\\times12$)} & "
              "\\multicolumn{3}{c}{Large ($25\\times24$)}\\\\\n"
              "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-10}\n"
              "Decision maker & Inf. (\\%) & Plan gap & Sec. & Inf. (\\%) & Plan gap & Sec. & Inf. (\\%) & Plan gap & Sec.",
              rows, "lrrrrrrrrr")

    # Table: by tightness x noise x shift (pooled over size)
    rows = []
    for tight in ("loose", "tight"):
        for noise in ("low", "high"):
            for shift in (False, True):
                d = df[(df.tight == tight) & (df.noise == noise) & (df["shift"] == shift)]
                if not len(d):
                    continue
                s = pick(d, "Siloed", "final")
                r = [tight.capitalize(), noise.capitalize(), "Yes" if shift else "No",
                     fmt(*est(s, "plan_gap")), fmt(*est(s, "real_gap"))]
                for k in ("RF", "NN"):
                    r += [fmt(*est(pick(d, k, "raw", nmax), "infeasible", 100), 0),
                          fmt(*est(pick(d, k, "hybrid", nmax), "plan_gap")),
                          fmt(*est(pick(d, k, "hybrid", nmax), "real_gap"))]
                rows.append(r)
    write_tex(os.path.join(tab, "conditions.tex"),
              " & & & \\multicolumn{2}{c}{Siloed gap} & \\multicolumn{3}{c}{Random forest} & "
              "\\multicolumn{3}{c}{Neural network}\\\\\n\\cmidrule(lr){4-5}\\cmidrule(lr){6-8}\\cmidrule(lr){9-11}\n"
              "Tightness & Noise & Shift & Plan & Realized & Raw inf. (\\%) & Hybrid plan & Hybrid realized & "
              "Raw inf. (\\%) & Hybrid plan & Hybrid realized", rows, "lllrrrrrrrr")

    # Table: realized cost above the perfect-information plan, by noise (no shift)
    rows = []
    for pol, use in [("Integrated", "exact"), ("Integrated 1 s", "quick"), ("Siloed", "final"),
                     ("RF", "hybrid"), ("NN", "hybrid"), ("RF", "guided"), ("NN", "guided")]:
        r = [LABEL[(pol, use)]]
        for noise in ("low", "high"):
            d = pick(ns, pol, use, nmax, noise=noise)
            r.append(fmt(*est(d, "hind_gap")) if len(d) and d.hind_gap.notna().any() else "--")
        rows.append(r)
    write_tex(os.path.join(tab, "realised.tex"),
              "Decision maker & Low noise & High noise", rows, "lrr")

    # numbers quoted in the text
    f = {}
    for size in SIZE_ORDER:
        t = test[test["size"] == size]
        if len(t):
            f[f"milp_stopped_{size}"] = float((t.int_status != "Optimal").mean())
            f[f"milp_maxgap_{size}"] = float(t.int_gap.max())
            f[f"milp_sec_{size}"] = float(t.int_sec.mean())
            f[f"silo_sec_{size}"] = float(t.silo_sec.mean())
            f[f"int_over_bound_{size}"] = float((t.int_plan / t.int_bound - 1).mean())
    for (pol, use), g in df.groupby(["policy", "use"]):
        f[f"sec_{pol}_{use}"] = float(g.sec.mean())
    for pol in ("RF", "NN"):
        g = df[df.policy == pol]
        if len(g):
            f[f"train_sec_{pol}_n{nmax}"] = float(g[g.n_train == nmax].train_sec.mean())
            f[f"tau_mean_{pol}"] = float(g.tau.mean())
            for shift in (False, True):
                for use in ("raw", "repaired", "hybrid", "guided"):
                    for n in sorted(g.n_train.dropna().unique()):
                        q = g[(g.use == use) & (g.n_train == n) & (g["shift"] == shift)]
                        if len(q):
                            f[f"{pol}_{use}_n{int(n)}_shift{int(shift)}_inf"] = float(q.infeasible.mean())
                            f[f"{pol}_{use}_n{int(n)}_shift{int(shift)}_gap"] = float(q.plan_gap.mean())
                    for size in SIZE_ORDER:
                        q = g[(g.use == use) & (g.n_train == nmax) & (g["shift"] == shift) & (g["size"] == size)]
                        if len(q):
                            f[f"{pol}_{use}_{size}_shift{int(shift)}_gap"] = float(q.plan_gap.mean())
                            f[f"{pol}_{use}_{size}_shift{int(shift)}_inf"] = float(q.infeasible.mean())
            # replicate means of the hybrid gap (no shift, largest training set)
            q = g[(g.use == "hybrid") & (g.n_train == nmax) & (g["shift"] == False)]
            f[f"{pol}_hybrid_rep_means"] = [round(float(v), 2) for v in q.groupby("rep").plan_gap.mean()]
    s = df[df.policy == "Siloed"]
    for shift in (False, True):
        for size in SIZE_ORDER:
            q = s[(s["shift"] == shift) & (s["size"] == size)]
            if len(q):
                f[f"silo_{size}_shift{int(shift)}_gap"] = float(q.plan_gap.mean())
                f[f"silo_{size}_shift{int(shift)}_handinf"] = float(q.infeasible.mean())
        for tight in ("loose", "tight"):
            q = s[(s["shift"] == shift) & (s.tight == tight)]
            f[f"silo_{tight}_shift{int(shift)}_gap"] = float(q.plan_gap.mean())
        for noise in ("low", "high"):
            q = s[(s["shift"] == shift) & (s.noise == noise)]
            f[f"silo_{noise}_shift{int(shift)}_plan"] = float(q.plan_gap.mean())
            f[f"silo_{noise}_shift{int(shift)}_real"] = float(q.real_gap.mean())
    qk = df[(df.policy == "Integrated 1 s")]
    for size in SIZE_ORDER:
        q = qk[(qk["size"] == size) & (qk["shift"] == False)]
        if len(q) and q.plan_gap.notna().any():
            f[f"quick_{size}_gap"] = float(q.plan_gap.mean())
    # cost of integrated plan with vs without shift (paired): the denominator effect
    a = test.pivot_table(index=["rep", "size", "tight", "noise", "i"], columns="shift", values="int_plan")
    f["int_cost_ratio_shift"] = float((a[True] / a[False]).mean())
    f["n_test_plants"] = int(len(test))
    f["n_labels"] = int(len(labels))
    f["label_gap_max"] = float(labels.gap.max()) if len(labels) else None
    f["label_sec_total_hours"] = float(labels.seconds.sum() / 3600) if len(labels) else None
    with open(os.path.join(tab, "facts.json"), "w") as fh:
        json.dump(f, fh, indent=1)
    return f


# ------------------------------------------------------------------ figures

def fig_gap_by_size(df, nmax, figdir):
    """Plan gap by size, test plants like training: panels loose / tight."""
    ns = df[df["shift"] == False]
    series = [("Integrated 1 s", "quick"), ("Siloed", "final"), ("RF", "hybrid"), ("NN", "hybrid"),
              ("RF", "guided"), ("NN", "guided")]
    fig, axes = plt.subplots(1, 2, figsize=(4.9, 2.7))
    xs = np.arange(3)
    off = np.linspace(-0.25, 0.25, len(series))
    for ax, tight in zip(axes, ("loose", "tight")):
        top = 0.0
        for o, (pol, use) in zip(off, series):
            d = pick(ns, pol, use, nmax, tight=tight)
            ms = [est(d[d["size"] == s], "plan_gap") for s in SIZE_ORDER]
            m = np.array([a for a, _ in ms]); se = np.array([b for _, b in ms])
            if np.isnan(m).all():
                continue
            if use == "quick" and m[-1] > 60:     # off the scale: mark it with an arrow instead
                ax.annotate(f"1-second MILP: {m[-1]:.0f}%", xy=(2 + o, 0.99), xycoords=("data", "axes fraction"),
                            xytext=(2 + o - 0.3, 0.90), textcoords=("data", "axes fraction"),
                            ha="right", va="center", fontsize=7, color=COL[pol],
                            arrowprops=dict(arrowstyle="->", color=COL[pol], lw=0.9))
                m[-1] = np.nan
            top = max(top, np.nanmax(m + 1.96 * se))
            filled = use not in ("quick",)
            ax.errorbar(xs + o, m, yerr=1.96 * se, color=COL[pol], marker=MARK[pol], ls=LS[use],
                        lw=1.1, capsize=0, elinewidth=0.9, mfc=COL[pol] if filled else SURF,
                        mec=COL[pol], mew=1.0)
        ax.axhline(0, color=INK2, lw=0.7)
        ax.set_ylim(-1, top * 1.12)
        ax.set_xticks(xs, [s.capitalize() for s in SIZE_ORDER])
        ax.set_xlim(-0.5, 2.5)
        panel_label(ax, f"({'a' if tight == 'loose' else 'b'}) {tight.capitalize()} limits")
    axes[0].set_ylabel("Cost above integrated MILP (%)")
    fig.legend(handles=[handle(p, u) for p, u in series], loc="lower center", ncol=3,
               bbox_to_anchor=(0.5, -0.02), handlelength=2.6)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    save(fig, figdir, "gap by size")


def fig_learning(df, figdir):
    """Training-set size: raw infeasibility and hybrid gap, without and with shift."""
    q = df[df.policy.isin(["RF", "NN"])]
    ns = sorted(q.n_train.dropna().unique())
    if not ns:
        return
    fig, axes = plt.subplots(1, 2, figsize=(4.9, 2.7))
    for k in ("RF", "NN"):
        for shift in (False, True):
            d = q[(q.policy == k) & (q["shift"] == shift)]
            ls = "-" if not shift else (0, (4, 2))
            mf = COL[k] if not shift else SURF
            for ax, use, col, sc in ((axes[0], "raw", "infeasible", 100), (axes[1], "hybrid", "plan_gap", 1)):
                dd = d[d.use == use]
                ms = [est(dd[dd.n_train == n], col, sc) for n in ns]
                ax.errorbar(ns, [a for a, _ in ms], yerr=[1.96 * b for _, b in ms], color=COL[k],
                            marker=MARK[k], ls=ls, mfc=mf, mec=COL[k], lw=1.1, capsize=0, elinewidth=0.9)
    for ax in axes:
        ax.set_xscale("log"); ax.set_xticks(ns, [str(int(n)) for n in ns]); ax.minorticks_off()
        ax.set_xlabel("Past plans used for training")
    axes[0].set_ylabel("Raw plans breaking a limit (%)")
    axes[1].set_ylabel("Hybrid cost above MILP (%)")
    axes[0].set_ylim(0, 105); axes[1].set_ylim(bottom=0)
    panel_label(axes[0], "(a) Raw prediction")
    panel_label(axes[1], "(b) Hybrid plan")
    hs = [Line2D([], [], color=COL["RF"], marker="^", label="RF, test like training"),
          Line2D([], [], color=COL["RF"], marker="^", ls=(0, (4, 2)), mfc=SURF, label="RF, shifted test"),
          Line2D([], [], color=COL["NN"], marker="D", label="NN, test like training"),
          Line2D([], [], color=COL["NN"], marker="D", ls=(0, (4, 2)), mfc=SURF, label="NN, shifted test")]
    fig.legend(handles=hs, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    save(fig, figdir, "learning curves")


def fig_time(df, nmax, figdir):
    """Seconds per decision by size (log scale), no shift."""
    ns = df[df["shift"] == False]
    series = [("Integrated", "exact"), ("Integrated 1 s", "quick"), ("Siloed", "final"),
              ("RF", "guided"), ("NN", "guided"), ("RF", "hybrid"), ("NN", "hybrid"), ("RF", "raw"), ("NN", "raw")]
    fig, ax = plt.subplots(figsize=(3.0, 2.6))
    xs = np.arange(3)
    for pol, use in series:
        d = pick(ns, pol, use, nmax)
        s = d.groupby("size", observed=True).sec.mean().reindex(SIZE_ORDER)
        if s.isna().all():
            continue
        filled = use not in ("quick", "raw")
        ax.plot(xs, s.values, color=COL[pol], marker=MARK[pol], ls=LS[use],
                mfc=COL[pol] if filled else SURF, mec=COL[pol])
    ax.set_yscale("log"); ax.grid(True, which="major", axis="y")
    ax.set_xticks(xs, [s.capitalize() for s in SIZE_ORDER]); ax.set_xlim(-0.3, 2.3)
    ax.set_ylabel("Seconds per decision (log scale)")
    ax.legend(handles=[handle(p, u) for p, u in series], loc="upper left", bbox_to_anchor=(1.0, 1.0),
              handlelength=2.6)
    save(fig, figdir, "time by size")


def fig_noise(df, nmax, figdir):
    """Plan gap versus realized gap, low and high noise (no shift)."""
    ns = df[df["shift"] == False]
    pols = [("Integrated 1 s", "quick"), ("Siloed", "final"), ("RF", "hybrid"), ("NN", "hybrid"),
            ("RF", "repaired"), ("NN", "repaired")]
    fig, axes = plt.subplots(1, 2, figsize=(4.9, 2.6), sharey=True)
    ys = np.arange(len(pols))[::-1]
    for ax, noise in zip(axes, ("low", "high")):
        for y, (pol, use) in zip(ys, pols):
            d = pick(ns, pol, use, nmax, noise=noise)
            mp, sp = est(d, "plan_gap"); mr, sr = est(d, "real_gap")
            if not np.isfinite(mp):
                continue
            ax.plot([mp, mr], [y, y], color=GRID, lw=2.2, zorder=1)
            ax.errorbar(mp, y + 0.12, xerr=1.96 * sp, color=COL[pol], marker=MARK[pol], mfc=SURF,
                        mec=COL[pol], capsize=0, lw=0.9)
            ax.errorbar(mr, y - 0.12, xerr=1.96 * sr, color=COL[pol], marker=MARK[pol], capsize=0, lw=0.9)
        ax.axvline(0, color=INK2, lw=0.7)
        ax.set_yticks(ys, [LABEL[p] for p in pols])
        ax.grid(True, axis="x"); ax.grid(False, axis="y")
        ax.set_xlabel("Cost above integrated MILP (%)")
        panel_label(ax, f"({'a' if noise == 'low' else 'b'}) {noise.capitalize()} demand noise")
    hs = [Line2D([], [], color=INK2, marker="o", mfc=SURF, ls="", label="On the forecast (plan)"),
          Line2D([], [], color=INK2, marker="o", ls="", label="On realized demand")]
    axes[1].tick_params(labelleft=False)
    fig.legend(handles=hs, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    save(fig, figdir, "plan vs realised")


# ------------------------------------------------------------------ M5 case

def m5_case(tab, figdir):
    out = os.path.join(ROOT, "results", "m5")
    frames = []
    facts = {}
    for tight in ("loose", "tight"):
        p = os.path.join(out, f"test {tight}.jsonl")
        if not os.path.exists(p):
            continue
        t = pd.read_json(p, lines=True)
        base = dict(g=t.g, origin=t.origin, tight=tight, rep=0)
        frames.append(pd.DataFrame({**base, "policy": "Integrated", "use": "exact", "plan_gap": 0.0,
                                    "real_gap": 0.0, "infeasible": 0, "sec": t.int_sec}))
        frames.append(pd.DataFrame({**base, "policy": "Siloed", "use": "final",
                                    "plan_gap": 100 * (t.silo_plan / t.int_plan - 1),
                                    "real_gap": 100 * (t.silo_real / t.int_real - 1),
                                    "infeasible": t.hand_infeasible, "sec": t.silo_sec}))
        for k, name in (("rf", "RF"), ("mlp", "NN")):
            p2 = os.path.join(out, f"ml {tight} {k}.jsonl")
            if not os.path.exists(p2):
                continue
            m = pd.read_json(p2, lines=True).merge(t[["g", "origin", "int_plan", "int_real"]], on=["g", "origin"])
            frames.append(pd.DataFrame({"g": m.g, "origin": m.origin, "tight": tight, "rep": 0,
                                        "policy": name, "use": m.use,
                                        "plan_gap": 100 * (m.plan / m.int_plan - 1),
                                        "real_gap": 100 * (m.real / m.int_real - 1),
                                        "infeasible": m.infeasible, "sec": m.sec}))
        facts[tight] = {"wape_mean": float(t.forecast_wape.mean()), "n_test": int(len(t)),
                        "int_gap_max": float(t.int_gap.max()), "int_sec": float(t.int_sec.mean())}
    if not frames:
        return
    d = pd.concat(frames, ignore_index=True)
    rows = []
    for pol, use in ARMS:
        if pol == "Integrated 1 s":
            continue
        r = [LABEL[(pol, use)]]
        for tight in ("loose", "tight"):
            q = d[(d.policy == pol) & (d.use == use) & (d.tight == tight)]
            if not len(q):
                r += ["--"] * 4
                continue
            r += [fmt(*est(q, "infeasible", 100), 0),
                  "--" if use == "raw" else ("0" if use == "exact" else fmt(*est(q, "plan_gap"))),
                  "--" if use == "raw" else ("0" if use == "exact" else fmt(*est(q, "real_gap"))),
                  f"{q.sec.mean():.3f}" if q.sec.mean() < 0.1 else f"{q.sec.mean():.1f}"]
        rows.append(r)
    write_tex(os.path.join(tab, "m5 case.tex"),
              " & \\multicolumn{4}{c}{Loose limits} & \\multicolumn{4}{c}{Tight limits}\\\\\n"
              "\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}\n"
              "Decision maker & Inf. (\\%) & Plan gap & Realized gap & Sec. & Inf. (\\%) & Plan gap & Realized gap & Sec.",
              rows, "lrrrrrrrr")
    for (pol, use, tight), q in d.groupby(["policy", "use", "tight"]):
        facts.setdefault(tight, {})[f"{pol}_{use}"] = {
            "inf": float(q.infeasible.mean()), "plan": float(q.plan_gap.mean()),
            "real": float(q.real_gap.mean()), "real_median": float(q.real_gap.median()),
            "sec": float(q.sec.mean())}
    with open(os.path.join(tab, "m5 facts.json"), "w") as fh:
        json.dump(facts, fh, indent=1)

    show = [("Siloed", "final"), ("RF", "repaired"), ("RF", "hybrid"), ("RF", "guided"),
            ("NN", "repaired"), ("NN", "hybrid"), ("NN", "guided")]
    fig, axes = plt.subplots(1, 2, figsize=(4.9, 2.7), sharey=True)
    for ax, tight in zip(axes, ("loose", "tight")):
        for j, (pol, use) in enumerate(show):
            v = d[(d.policy == pol) & (d.use == use) & (d.tight == tight)].real_gap.to_numpy(float)
            if not len(v):
                continue
            y = len(show) - 1 - j
            jit = np.random.default_rng(j).uniform(-0.18, 0.18, len(v))
            ax.scatter(v, y + jit, s=5, color=COL[pol], alpha=0.35, lw=0)
            q1, q2, q3 = np.percentile(v, [25, 50, 75])
            ax.plot([q1, q3], [y, y], color=INK, lw=1.6)
            ax.plot([q2], [y], marker="|", color=INK, ms=9, mew=1.6)
        ax.axvline(0, color=INK2, lw=0.7)
        ax.set_yticks(range(len(show))[::-1], [LABEL[s] for s in show])
        ax.grid(True, axis="x"); ax.grid(False, axis="y")
        ax.set_xlabel("Realized cost above integrated MILP (%)")
        panel_label(ax, f"({'a' if tight == 'loose' else 'b'}) {tight.capitalize()} limits")
    axes[1].tick_params(labelleft=False)
    fig.tight_layout()
    save(fig, figdir, "m5 case")


def main(pilot):
    style()
    out = os.path.join(ROOT, "results", "pilot" if pilot else "full")
    tab = os.path.join(ROOT, "tables", "pilot") if pilot else os.path.join(ROOT, "tables")
    figdir = os.path.join(ROOT, "figures", "pilot") if pilot else os.path.join(ROOT, "figures")
    os.makedirs(tab, exist_ok=True); os.makedirs(figdir, exist_ok=True)
    nmax = max(json.load(open(os.path.join(out, "config.json")))["n_train"])
    test, ml, labels, extra = load(out)
    df = long_table(test, ml, extra)
    df.to_csv(os.path.join(tab, "long results.csv.gz"), index=False)
    f = tex_tables(test, df, labels, nmax, tab)
    fig_gap_by_size(df, nmax, figdir)
    fig_learning(df, figdir)
    fig_time(df, nmax, figdir)
    fig_noise(df, nmax, figdir)
    if not pilot:
        m5_case(tab, figdir)
    print(open(os.path.join(tab, "main results.tex")).read())
    print({k: v for k, v in f.items() if "rep_means" in k or k.startswith("silo_") and "shift0" in k})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true")
    main(ap.parse_args().pilot)
