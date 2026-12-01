"""Poster figures (36 x 24 in poster, 4 columns), drawn at their printed size in one style.

    python sim/run.py --config sim/configs/{sweep,accumulate,w3match}.yaml   # simulator CSVs -> results/
    python poster/make_figures.py                                           # -> poster/figures/*.svg (+ .png previews)

Data: lm/summary/gpt_v2_all.csv (W3, tiny GPT), results/{sweep,accumulate,w3match} (W2 simulator).
Theory quantities (one-step bound L_t, P3 closure, regime rule) are imported from sim/poster.py so the
poster uses exactly the definitions in Michel's code and Mohit's notes; nothing is recomputed differently.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "poster" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# sim/poster.py does `from plots import load`, so sim/ must be first on the path (lm/ has its own plots.py)
sys.path.insert(0, str(ROOT / "sim"))
_spec = importlib.util.spec_from_file_location("simposter", ROOT / "sim" / "poster.py")
sp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sp)
sp.save = lambda fig, name: plt.close(fig)   # never overwrite Michel's committed figures from here

S1, S2, S3, S4, S5 = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#7a52c7"
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#ffffff"
plt.rcParams.update({
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False,
    "axes.spines.right": False, "lines.linewidth": 3.2, "legend.frameon": False,
    "font.family": "Arial", "font.size": 17, "axes.labelsize": 17, "xtick.labelsize": 15,
    "ytick.labelsize": 15, "svg.fonttype": "none", "hatch.linewidth": 1.2,
})
W = 7.7                      # printed width of one column's figure, inches
LIMIT = 49000 / 50000        # 1/(1+rho) in the W3 world: output as false as a uniform guess

GPT = pd.read_csv(ROOT / "lm" / "summary" / "gpt_v2_all.csv")
SW = sp.load(ROOT / "results" / "sweep")
ACC = sp.load(ROOT / "results" / "accumulate")
W3 = sp.load(ROOT / "results" / "w3match")
pick = sp.pick


def gpt(setting):
    d = GPT[GPT.setting == setting]
    assert len(d), setting
    return d


def band(ax, d, key, c, ls="-", lw=None, tmax=11):
    a = d[d.t <= tmax].groupby("t")[key].agg(["mean", "std"])
    ax.fill_between(a.index, a["mean"] - a["std"], a["mean"] + a["std"], color=c, alpha=0.15, lw=0)
    ax.plot(a.index, a["mean"], color=c, ls=ls, lw=lw or plt.rcParams["lines.linewidth"])
    return a["mean"]


def lab(ax, x, y, text, c, ha="left", size=16, **kw):
    ax.text(x, y, text, color=c, fontsize=size, fontweight="bold", ha=ha, va="center", **kw)


def save(fig, name):
    for ext in ("svg", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=150 if ext == "png" else None, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print("wrote", name)


def sim_w3(**kw):
    d = pick(W3, **kw)
    assert len(d), kw
    return d


# 1. Where the falsehood comes from: h = inherited + new (Lemma 4), simulator in the GPT's world -------------
def fig_decomp():
    d = sim_w3(rule="good_turing", filt="none", lam=0.0, mode="replace")
    d = d[d.t <= 11]
    assert ((1 - d.m) * d.phi + d.m * d.f_unseen - d.h).abs().max() < 1e-9   # exact identity
    a = d.assign(inh=(1 - d.m) * d.phi, new=d.m * d.f_unseen).groupby("t")[["inh", "new", "h"]].mean()
    fig, ax = plt.subplots(figsize=(W, 3.15))
    ax.stackplot(a.index, a.inh, a.new, colors=[S5, S2], alpha=0.85, lw=0)
    ax.plot(a.index, a.h, color=INK, lw=2)
    ax.axhline(LIMIT, color=INK2, lw=1.2, ls=":")
    lab(ax, 2.15, 0.11, "inherited:\ncopied falsehoods", "white", size=14)
    lab(ax, 4.9, 0.55, "new: mass on unseen facts,\nwhich are ~98% false", "white", size=15)
    ax.text(0.15, 0.93, "total h", color=INK, fontsize=14, fontweight="bold")
    ax.set(xlim=(0, 11), ylim=(0, 1.02), xlabel="generation", ylabel="false share")
    save(fig, "f_decomp")


# 2. Hero: hallucination compounds, simulator and tiny GPT in the same world --------------------------------
def fig_compound():
    sim = pick(W3, filt="none", mode="replace", lam=0.0)
    fig, ax = plt.subplots(figsize=(W, 4.2))
    band(ax, pick(sim, rule="good_turing"), "h", S2, ls=(0, (2, 1.5)))
    band(ax, gpt("conv_T1.5"), "h", S2)
    band(ax, gpt("early_T1"), "h", S4)
    band(ax, gpt("conv_T1"), "h", S1)
    band(ax, pick(sim, rule="empirical"), "h", S1, ls=(0, (2, 1.5)))
    ax.axhline(LIMIT, color=INK2, lw=1.2, ls=":")
    x = 11.3
    lab(ax, x, 1.02, "sim: full breadth", S2, size=15)
    lab(ax, x, 0.90, "GPT, T = 1.5", S2, size=15)
    lab(ax, x, 0.75, "GPT, under-trained", S4, size=15)
    lab(ax, x, 0.10, "GPT, fully trained", S1, size=15)
    lab(ax, x, -0.02, "sim: no breadth", S1, size=15)
    fig.subplots_adjust(right=0.72)
    ax.text(0.1, LIMIT - 0.05, "all-false limit 1/(1+ρ)", color=INK2, fontsize=14)
    ax.set(xlim=(0, 11), ylim=(-0.04, 1.06), xlabel="generation",
           ylabel="share of output that is false")
    ax.set_xticks(range(0, 12, 2))
    save(fig, "f_compound")


# 3. Theory: one-step lower bound (Thm 5) vs simulator -----------------------------------------------------
def fig_theory():
    plt.close("all")
    d = sp.fig_theory(SW)            # Michel's function computes L_t exactly per the notes, returns the frame
    plt.close("all")
    v = d[d.valid]
    hit = (v.h_next >= v.L).mean()
    agg = v.groupby(["lam", "n", "t"])[["L", "h_next"]].mean().reset_index()
    fig, ax = plt.subplots(figsize=(W, 3.9))
    for lam, c in zip([0.0, 0.3, 0.7], [S2, S1, S3]):
        g = agg[np.isclose(agg.lam, lam)]
        ax.scatter(g.L, g.h_next, s=34, color=c, alpha=0.75, lw=0)
    ax.plot([0, 1], [0, 1], color=INK2, lw=1.6, ls="--")
    ax.text(0.66, 0.53, "measured = bound", color=INK2, fontsize=14, rotation=31, rotation_mode="anchor")
    ax.text(0.02, 0.97, f"holds in {hit:.1%} of {len(v):,} steps", color=INK, fontsize=16, fontweight="bold", va="top")
    for lam, c, (x, y) in zip([0.0, 0.3, 0.7], [S2, S1, S3], [(0.78, 0.97), (0.42, 0.74), (0.04, 0.52)]):
        ax.text(x, y, f"λ = {lam}", color=c, fontsize=15, fontweight="bold")
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="theory: lower bound on next h (Thm 5)",
           ylabel="simulator: measured next h")
    save(fig, "f_theory")
    return hit, len(v)


# 4. Fresh data lowers but does not stop it (simulator, 30 generations) -----------------------------------
def fig_fresh():
    d = pick(SW, rule="good_turing", filt="none", iff=0.0, gt_n1="raw")
    last = d[d.t == d.t.max()]
    ranks = np.arange(1, 2001, dtype=float)
    p = ranks ** -1.1
    p /= p.sum()
    fig, ax = plt.subplots(figsize=(W, 4.3))
    grid = np.linspace(0, 0.95, 80)
    for n, c, dy in zip([200, 800, 3200], ["#9ec5f0", "#2a78d6", "#123a6e"], [0.0, 0.0, -0.02]):
        a = last[last.n == n].groupby("lam").h.agg(["mean", "std"])
        ax.errorbar(a.index, a["mean"], yerr=a["std"], color=c, marker="o", ms=8, mec=SURF, mew=1.5, lw=3)
        ax.plot(grid, [sp.closure_h(l, n, 2000, 20000, p, valid_only=True) for l in grid], color=c, ls="--", lw=2)
        lab(ax, 0.93, a["mean"].loc[0.9] + dy, f"n = {n}", c, size=15)
    ax.axhline(0.1, color=INK2, lw=1, ls=":")
    ax.text(1.1, 0.97, "solid: simulator\ndashed: theory estimate (P3)", color=INK2, fontsize=14, ha="right", va="top")
    ax.text(0.0, 0.06, "h = 0.1", color=INK2, fontsize=13)
    ax.set(xlim=(-0.02, 1.12), ylim=(0, 1), xlabel="fraction of fresh real data each generation (λ)",
           ylabel="false share after 30 gens")
    save(fig, "f_fresh")


# 5. Regime map (Michel's classifier, unchanged) -------------------------------------------------------------
def fig_regimes():
    panels = [
        ("with breadth\n(Good-Turing)", pick(SW, rule="good_turing", filt="none", iff=0.0, gt_n1="raw")),
        ("with breadth\n+ keep old data", pick(ACC, rule="good_turing", iff=0.0)),
        ("no breadth,\n5% false at start", pick(SW, rule="empirical", filt="none", iff=0.05)),
    ]
    names = list(sp.REGIMES)
    cmap = matplotlib.colors.ListedColormap([sp.REGIMES[k][0] for k in names])
    fig, axes = plt.subplots(1, 3, figsize=(W, 3.1), sharey=True)
    for ax, (ttl, d) in zip(axes, panels):
        lams, ns = sorted(d.lam.unique()), sorted(d.n.unique())
        grid = np.zeros((len(lams), len(ns)), dtype=int)
        for i, lam in enumerate(lams):
            for j, n in enumerate(ns):
                g = d[(d.lam == lam) & (d.n == n)]
                r = sp.regime(g)
                grid[i, j] = names.index(r)
                if any(sp.regime(gs) != r for _, gs in g.groupby("seed")):
                    ax.add_patch(matplotlib.patches.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, hatch="//",
                                                              edgecolor="white", lw=0))
        ax.imshow(grid, origin="lower", aspect="auto", cmap=cmap, vmin=-0.5, vmax=len(names) - 0.5)
        ax.set_xticks([0, 2, 4], [ns[0], ns[2], ns[4]], fontsize=13)
        ax.set_yticks(range(len(lams)), lams, fontsize=13)
        ax.grid(False)
        ax.set_title(ttl, fontsize=15, fontweight="bold", color=INK, loc="left")
        ax.set_xlabel("samples / gen", fontsize=14)
    axes[0].set_ylabel("fresh data λ", fontsize=15)
    short = {"stable": "stable", "hallucinating": "hallucinating (h ≥ 0.1)",
             "silent collapse": "silent collapse (forgets truths)",
             "collapse that keeps false facts": "collapse that keeps falsehoods"}
    handles = [matplotlib.patches.Patch(color=sp.REGIMES[k][0], label=short[k]) for k in names]
    fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=14, bbox_to_anchor=(0.5, -0.17),
               handlelength=1.2, columnspacing=1.2)
    fig.tight_layout(w_pad=0.6)
    save(fig, "f_regimes")


# 6. Keep old data: only works when compute grows with the data (GPT, T = 1.5) ------------------------------
def fig_accumulate():
    fig, ax = plt.subplots(figsize=(W, 4.2))
    rows = [("conv_T1.5", S2, "replace data"), ("conv_T1.5_acc_fc", S5, "keep old,\nsame compute"),
            ("conv_T1.5_acc", INK, "keep old,\nmore compute")]
    for s, c, _ in rows:
        band(ax, gpt(s), "h", c)
    for (s, c, text), y in zip(rows, [0.94, 0.70, 0.30]):
        acc = gpt(s)
        acc = acc[acc.t == 11].acc_p.mean()
        lab(ax, 11.3, y, f"{text}\naccuracy {acc:.2f}", c, size=14)
    fig.subplots_adjust(right=0.70)
    ax.set(xlim=(0, 11), ylim=(0, 1), xlabel="generation", ylabel="share of output that is false")
    ax.set_xticks(range(0, 12, 2))
    save(fig, "f_accumulate")


# 7. Every fix has a cost: GPT (filled) and simulator (hollow) in the same world, generation 11 --------------
def fig_fixes():
    t = 11
    fixes = [  # label, color, GPT setting, simulator selector (None = no counterpart), label offset (pts)
        ("no fix", S2, "conv_T1.5", dict(rule="good_turing", filt="none", lam=0.0, mode="replace"), (-10, 16, "right")),
        ("30% fresh data", S1, "conv_T1.5_lam0.3",
         dict(rule="good_turing", filt="none", lam=0.3, mode="replace"), (12, 14, "left")),
        ("drop facts seen once", S4, "conv_T1.5_drop1",
         dict(rule="good_turing", filt="drop_singletons", lam=0.0, mode="replace", gt_n1="filtered"), (10, 18, "left")),
        ("fact-checker (50%)", S3, "conv_T1.5_verify0.5",
         dict(rule="good_turing", filt="fact_check", lam=0.0, mode="replace", gt_n1="filtered"), (14, -20, "left")),
        ("keep old data", INK, "conv_T1.5_acc",
         dict(rule="good_turing", filt="none", lam=0.0, mode="accumulate"), (0, 22, "center")),
        ("keep old data,\nsame compute", S5, "conv_T1.5_acc_fc", None, (0, 32, "center")),
    ]
    fig, ax = plt.subplots(figsize=(W, 5.0))
    for name, c, gs, sel, (dx, dy, ha) in fixes:
        g = gpt(gs)
        g = g[g.t == t]
        gx, gy = g.h.mean(), g.coverage.mean()
        if sel is not None:
            s = sim_w3(**sel)
            s = s[s.t == t]
            sx, sy = s.h.mean(), s.c.mean()
            ax.plot([gx, sx], [gy, sy], color=c, lw=1.4, alpha=0.6, zorder=1)
            ax.scatter(sx, sy, s=150, facecolor=SURF, edgecolor=c, lw=2.6, zorder=3)
        ax.scatter(gx, gy, s=210, color=c, edgecolor=SURF, lw=1.5, zorder=4)
        ax.annotate(name, (gx, gy), xytext=(dx, dy), textcoords="offset points", ha=ha, va="center",
                    fontsize=15, fontweight="bold", color=c)
    ax.axhline(0.505, color=INK2, lw=1.2, ls=":")
    ax.text(1.0, 0.525, "generation 0", color=INK2, fontsize=13, ha="right")
    ax.scatter([], [], s=160, color=INK2, label="tiny GPT")
    ax.scatter([], [], s=130, facecolor=SURF, edgecolor=INK2, lw=2.4, label="simulator")
    ax.legend(loc="upper left", fontsize=15, handletextpad=0.2)
    ax.set(xlim=(-0.03, 1.03), ylim=(0, 0.75), xlabel="share of output that is false  (lower is better)",
           ylabel="true facts still in its data")
    save(fig, "f_fixes")


# 8. Real networks repeat the same falsehoods; the idealized learner spreads them -----------------------------
def fig_concentrate():
    t = 11
    sim = sim_w3(rule="good_turing", filt="none", lam=0.0, mode="replace")
    rows = [("simulator (Good-Turing)", sim[sim.t == t].false_repeated_frac, S2, True),
            ("GPT, T = 1.5", gpt("conv_T1.5").query("t == @t").false_repeated_frac, S2, False),
            ("GPT, under-trained", gpt("early_T1").query("t == @t").false_repeated_frac, S4, False),
            ("GPT, fully trained", gpt("conv_T1").query("t == @t").false_repeated_frac, S1, False)]
    fig, ax = plt.subplots(figsize=(W, 3.9))
    for i, (name, v, c, hollow) in enumerate(rows):
        y = len(rows) - 1 - i
        kw = dict(facecolor=SURF, edgecolor=c, lw=2.6) if hollow else dict(color=c)
        ax.barh(y, v.mean(), height=0.62, **kw)
        ax.errorbar(v.mean(), y, xerr=v.std(), color=INK2, lw=1.4, capsize=3)
        ax.text(v.mean() + v.std() + 0.02, y, f"{v.mean():.0%}", va="center", fontsize=16, fontweight="bold", color=c)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows][::-1], fontsize=15)
    ax.set(xlim=(0, 1), xlabel="share of false text on falsehoods repeated ≥ 2 times (gen 11)")
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.grid(axis="y", visible=False)
    save(fig, "f_concentrate")


if __name__ == "__main__":
    fig_decomp()
    fig_compound()
    hit, nsteps = fig_theory()
    fig_fresh()
    fig_regimes()
    fig_accumulate()
    fig_fixes()
    fig_concentrate()
    print(f"theory bound holds in {hit:.4f} of {nsteps} steps")
