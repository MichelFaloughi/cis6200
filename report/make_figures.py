"""Figures for the final report (ICLR template, text width 5.5 in), drawn at printed size.

    python report/make_figures.py [OUTDIR]      # default OUTDIR: report/ (next to report.tex)

Same data and definitions as the poster (poster/make_figures.py, which imports sim/poster.py):
lm/summary/gpt_v2_all.csv (tiny GPT) and results/{sweep,accumulate,w3match} (simulator).
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("pf", ROOT / "poster" / "make_figures.py")
pf = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pf)          # loads data and helpers; its __main__ block does not run
sp, gpt, sim_w3, pick = pf.sp, pf.gpt, pf.sim_w3, pf.pick
S1, S2, S3, S4, S5, INK, INK2, SURF = pf.S1, pf.S2, pf.S3, pf.S4, pf.S5, pf.INK, pf.INK2, pf.SURF
LIMIT = pf.LIMIT

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "report"
OUT.mkdir(parents=True, exist_ok=True)
TW = 5.5  # text width, inches

plt.rcParams.update({
    "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
    "axes.titlesize": 7.5, "lines.linewidth": 1.4, "grid.linewidth": 0.5, "axes.linewidth": 0.6,
    "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2, "ytick.major.size": 2,
    "pdf.fonttype": 42, "legend.fontsize": 6.5,
})


def band(ax, d, key, c, ls="-", tmax=11):
    a = d[d.t <= tmax].groupby("t")[key].agg(["mean", "std"])
    ax.fill_between(a.index, a["mean"] - a["std"], a["mean"] + a["std"], color=c, alpha=0.18, lw=0)
    ax.plot(a.index, a["mean"], color=c, ls=ls)
    return a["mean"]


def title(ax, letter, text):
    ax.set_title(f"({letter}) {text}", loc="left", color=INK, fontweight="bold")


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("wrote", OUT / name)


# Figure 1: mechanism, compounding, theory check -----------------------------------------------------------
def fig_main():
    theory = sp.fig_theory(pf.SW)   # per-step bound L_t and next h, computed by Michel's code
    plt.close("all")
    fig, axes = plt.subplots(1, 3, figsize=(TW, 1.75), gridspec_kw=dict(width_ratios=[1, 1.55, 1]))

    ax = axes[0]
    d = sim_w3(rule="good_turing", filt="none", lam=0.0, mode="replace")
    d = d[d.t <= 11]
    assert ((1 - d.m) * d.phi + d.m * d.f_unseen - d.h).abs().max() < 1e-9   # identity (1) holds exactly
    a = d.assign(inh=(1 - d.m) * d.phi, new=d.m * d.f_unseen).groupby("t")[["inh", "new", "h"]].mean()
    ax.stackplot(a.index, a.inh, a.new, colors=[S5, S2], alpha=0.85, lw=0)
    ax.plot(a.index, a.h, color=INK, lw=1)
    ax.text(5.6, 0.12, "inherited", color="white", fontsize=6.5, fontweight="bold", ha="center")
    ax.text(6.2, 0.55, "new", color="white", fontsize=6.5, fontweight="bold", ha="center")
    ax.set(xlim=(0, 11), ylim=(0, 1.02), xlabel="generation", ylabel="hallucination rate $h$")
    ax.set_xticks(range(0, 12, 2))
    title(ax, "a", "Simulator, $h$ split")

    ax = axes[1]
    sim = pick(pf.W3, filt="none", mode="replace", lam=0.0)
    band(ax, pick(sim, rule="good_turing"), "h", S2, ls=(0, (2, 1.5)))
    band(ax, gpt("conv_T1.5"), "h", S2)
    band(ax, gpt("early_T1"), "h", S4)
    band(ax, gpt("conv_T1"), "h", S1)
    band(ax, pick(sim, rule="empirical"), "h", S1, ls=(0, (2, 1.5)))
    ax.axhline(LIMIT, color=INK2, lw=0.6, ls=":")
    for y, text, c in [(1.03, "sim, Good–Turing", S2), (0.89, "GPT, $T = 1.5$", S2),
                       (0.74, "GPT, early-stopped", S4), (0.10, "GPT, trained to fit", S1),
                       (-0.03, "sim, max. likelihood", S1)]:
        ax.text(11.4, y, text, color=c, fontsize=6.3, va="center", fontweight="bold")
    ax.set(xlim=(0, 11), ylim=(-0.05, 1.06), xlabel="generation")
    ax.set_xticks(range(0, 12, 2))
    title(ax, "b", "Breadth decides")

    ax = axes[2]
    v = theory[theory.valid]
    hit = (v.h_next >= v.L).mean()
    agg = v.groupby(["lam", "n", "t"])[["L", "h_next"]].mean().reset_index()
    for lam, c, (x, y) in zip([0.0, 0.3, 0.7], [S2, S1, S3], [(0.62, 0.30), (0.62, 0.20), (0.62, 0.10)]):
        g = agg[np.isclose(agg.lam, lam)]
        ax.scatter(g.L, g.h_next, s=5, color=c, alpha=0.75, lw=0)
        ax.text(x, y, f"$\\lambda = {lam}$", color=c, fontsize=6.3, fontweight="bold")
    ax.plot([0, 1], [0, 1], color=INK2, lw=0.8, ls="--")
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Theorem 1 lower bound", ylabel="simulated $h_{t+1}$")
    title(ax, "c", "Bound vs. simulator")

    fig.tight_layout(w_pad=0.2)
    pos = axes[1].get_position()
    axes[1].set_position([pos.x0, pos.y0, pos.width * 0.6, pos.height])
    save(fig, "fig_main")
    print(f"  bound holds in {hit:.4f} of {len(v)} valid steps")


# Figure 2: every fix trades falsehood for forgetting; GPTs repeat falsehoods ---------------------------------
def fig_fixes():
    t = 11
    fixes = [
        ("no fix", S2, "conv_T1.5", dict(rule="good_turing", filt="none", lam=0.0, mode="replace"), (-4, 7, "right")),
        ("30% fresh", S1, "conv_T1.5_lam0.3", dict(rule="good_turing", filt="none", lam=0.3, mode="replace"),
         (5, 6, "left")),
        ("drop singletons", S4, "conv_T1.5_drop1",
         dict(rule="good_turing", filt="drop_singletons", lam=0.0, mode="replace", gt_n1="filtered"), (4, 7, "left")),
        ("fact-checker", S3, "conv_T1.5_verify0.5",
         dict(rule="good_turing", filt="fact_check", lam=0.0, mode="replace", gt_n1="filtered"), (6, -6, "left")),
        ("keep old data", INK, "conv_T1.5_acc", dict(rule="good_turing", filt="none", lam=0.0, mode="accumulate"),
         (0, 8, "center")),
        ("keep old data,\nfixed compute", S5, "conv_T1.5_acc_fc", None, (0, 11, "center")),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(TW, 1.85), gridspec_kw=dict(width_ratios=[1.35, 1]))
    ax = axes[0]
    for name, c, gs, sel, (dx, dy, ha) in fixes:
        g = gpt(gs)
        g = g[g.t == t]
        gx, gy = g.h.mean(), g.coverage.mean()
        if sel is not None:
            s = sim_w3(**sel)
            s = s[s.t == t]
            sx, sy = s.h.mean(), s.c.mean()
            ax.plot([gx, sx], [gy, sy], color=c, lw=0.7, alpha=0.6, zorder=1)
            ax.scatter(sx, sy, s=18, facecolor=SURF, edgecolor=c, lw=1.1, zorder=3)
        ax.scatter(gx, gy, s=26, color=c, edgecolor=SURF, lw=0.6, zorder=4)
        ax.annotate(name, (gx, gy), xytext=(dx, dy), textcoords="offset points", ha=ha, va="center",
                    fontsize=6.3, fontweight="bold", color=c)
    ax.axhline(0.495, color=INK2, lw=0.6, ls=":")
    ax.text(1.0, 0.465, "generation 0", color=INK2, fontsize=6, ha="right")
    ax.scatter([], [], s=22, color=INK2, label="GPT")
    ax.scatter([], [], s=18, facecolor=SURF, edgecolor=INK2, lw=1.1, label="simulator")
    ax.legend(loc="lower center", handletextpad=0.1, borderaxespad=0.2, ncol=2)
    ax.set(xlim=(-0.03, 1.03), ylim=(0, 0.78), xlabel="hallucination rate $h$ (generation 11)",
           ylabel="coverage (true facts in data)")
    title(ax, "a", "Every fix has a cost")

    ax = axes[1]
    sim = sim_w3(rule="good_turing", filt="none", lam=0.0, mode="replace")
    rows = [("simulator, Good–Turing", sim[sim.t == t].false_repeated_frac, S2, True),
            ("GPT, $T = 1.5$", gpt("conv_T1.5").query("t == @t").false_repeated_frac, S2, False),
            ("GPT, early-stopped", gpt("early_T1").query("t == @t").false_repeated_frac, S4, False),
            ("GPT, trained to fit", gpt("conv_T1").query("t == @t").false_repeated_frac, S1, False)]
    for i, (name, v, c, hollow) in enumerate(rows):
        y = len(rows) - 1 - i
        kw = dict(facecolor=SURF, edgecolor=c, lw=1.1) if hollow else dict(color=c)
        ax.barh(y, v.mean(), height=0.6, **kw)
        ax.errorbar(v.mean(), y, xerr=v.std(), color=INK2, lw=0.7, capsize=1.5)
        ax.text(v.mean() + v.std() + 0.03, y, f"{v.mean():.0%}", va="center", fontsize=6.5,
                fontweight="bold", color=c)
        print(f"  repeated-false share {name}: {v.mean():.3f}")
    ax.set_yticks(range(len(rows)), [r[0] for r in rows][::-1])
    ax.set(xlim=(0, 1), xlabel="false mass on false facts seen $\\geq 2$ times")
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.grid(axis="y", visible=False)
    title(ax, "b", "GPTs repeat falsehoods")
    fig.tight_layout(w_pad=0.8)
    save(fig, "fig_fixes")


# Appendix: fresh data floor, regimes, keep-old-data curves ---------------------------------------------------
def fig_fresh_accumulate():
    fig, axes = plt.subplots(1, 2, figsize=(TW, 2.0))
    ax = axes[0]
    d = pick(pf.SW, rule="good_turing", filt="none", iff=0.0, gt_n1="raw")
    last = d[d.t == d.t.max()]
    for n, c in zip([200, 800, 3200], ["#9ec5f0", "#2a78d6", "#123a6e"]):
        a = last[last.n == n].groupby("lam").h.agg(["mean", "std"])
        ax.errorbar(a.index, a["mean"], yerr=a["std"], color=c, marker="o", ms=2.5, lw=1.1, label=f"$n = {n}$")
    ax.axhline(0.1, color=INK2, lw=0.6, ls=":")
    ax.legend(loc="upper right")
    ax.set(xlim=(-0.03, 0.95), ylim=(0, 1), xlabel="fresh-data fraction $\\lambda$",
           ylabel="$h$ after 30 generations")
    title(ax, "a", "Simulator: fresh data")
    ax = axes[1]
    rows = [("conv_T1.5", S2, "replace"), ("conv_T1.5_acc_fc", S5, "keep old, fixed compute"),
            ("conv_T1.5_acc", INK, "keep old, growing compute")]
    for s, c, lab in rows:
        band(ax, gpt(s), "h", c)
        ax.plot([], [], color=c, label=lab)
    ax.legend(loc="upper left")
    ax.set(xlim=(0, 11), ylim=(0, 1), xlabel="generation", ylabel="hallucination rate $h$")
    ax.set_xticks(range(0, 12, 2))
    title(ax, "b", "GPT ($T = 1.5$): keeping old data")
    fig.tight_layout(w_pad=1.0)
    save(fig, "fig_fresh_accumulate")


def fig_regimes():
    panels = [
        ("Good–Turing", pick(pf.SW, rule="good_turing", filt="none", iff=0.0, gt_n1="raw")),
        ("Good–Turing, keep old data", pick(pf.ACC, rule="good_turing", iff=0.0)),
        ("max. likelihood, 5% false at $t = 0$", pick(pf.SW, rule="empirical", filt="none", iff=0.05)),
    ]
    names = list(sp.REGIMES)
    cmap = matplotlib.colors.ListedColormap([sp.REGIMES[k][0] for k in names])
    fig, axes = plt.subplots(1, 3, figsize=(TW, 1.9), sharey=True)
    for ax, (ttl, d) in zip(axes, panels):
        lams, ns = sorted(d.lam.unique()), sorted(d.n.unique())
        grid = np.zeros((len(lams), len(ns)), dtype=int)
        for i, lam in enumerate(lams):
            for j, n in enumerate(ns):
                g = d[(d.lam == lam) & (d.n == n)]
                r = sp.regime(g)
                grid[i, j] = names.index(r)
                if any(sp.regime(gs) != r for _, gs in g.groupby("seed")):
                    ax.add_patch(matplotlib.patches.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, hatch="////",
                                                              edgecolor="white", lw=0))
        ax.imshow(grid, origin="lower", aspect="auto", cmap=cmap, vmin=-0.5, vmax=len(names) - 0.5)
        ax.set_xticks(range(len(ns)), ns, fontsize=5.5)
        ax.set_yticks(range(len(lams)), lams, fontsize=5.5)
        ax.grid(False)
        ax.set_title(ttl, fontsize=6.8, color=INK, loc="left")
        ax.set_xlabel("$n$ (samples per generation)")
    axes[0].set_ylabel("fresh-data fraction $\\lambda$")
    short = {"stable": "stable", "hallucinating": "hallucinating ($h \\geq 0.1$)",
             "silent collapse": "silent collapse (forgets true facts)",
             "collapse that keeps false facts": "collapse that keeps false facts"}
    handles = [matplotlib.patches.Patch(color=sp.REGIMES[k][0], label=short[k]) for k in names]
    fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.1), handlelength=1,
               columnspacing=1.0)
    fig.tight_layout(w_pad=0.5)
    save(fig, "fig_regimes")


if __name__ == "__main__":
    fig_main()
    fig_fixes()
    fig_fresh_accumulate()
    fig_regimes()
