"""Poster figures for W2 (sim), styled like lm/plots.py so the poster reads as one piece.

Usage:
    python sim/poster.py            # reads results/{sweep,accumulate,w3match,horizon,zipf}, writes sim/figures/

Every number drawn here comes from the CSVs in results/. Theory curves follow Mohit's notes
(TheoryNotesCIS6200.pdf, P1-P3) and are labelled as bounds or closures.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plots import load

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
OUT = ROOT / "sim" / "figures"

# palette and style copied from lm/plots.py
S1, S2, S3, S4, S5 = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#7a52c7"
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
plt.rcParams.update({
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False,
    "axes.spines.right": False, "axes.titleweight": "bold", "axes.titlecolor": INK, "lines.linewidth": 3,
    "legend.frameon": False, "font.family": "DejaVu Sans",
    "font.size": 15, "axes.titlesize": 17, "axes.labelsize": 15, "xtick.labelsize": 13, "ytick.labelsize": 13,
})

# terminal generation used for regime labels; regime thresholds are documented in shared/model.md
COLLAPSE_RATIO, H_FALSE, H_HIGH = 0.5, 0.01, 0.1
REGIMES = {  # name -> legend text
    "stable": (S3, "stable: h < 0.1, keeps at least half its true facts"),
    "hallucinating": (S2, "hallucinating: h ≥ 0.1"),
    "silent collapse": (S1, "silent collapse: h < 0.01, loses over half its true facts"),
    "collapse that keeps false facts": (S5, "collapse that keeps false facts: 0.01 ≤ h < 0.1"),
}


def band(ax, g, key, color, label=None, ls="-", lw=None):
    a = g.groupby("t")[key].agg(["mean", "std"])
    ax.fill_between(a.index, a["mean"] - a["std"], a["mean"] + a["std"], color=color, alpha=0.15, lw=0)
    ax.plot(a.index, a["mean"], color=color, ls=ls, label=label, lw=lw or plt.rcParams["lines.linewidth"])
    return a["mean"]


def end_label(ax, series, text, color, dy=0.0, ha="right", x=None):
    x = series.index[-1] if x is None else x
    ax.annotate(text, (x, series.loc[x] + dy), ha=ha, va="center", fontsize=13, color=color, fontweight="bold")


def title(fig, text):
    fig.suptitle(text, x=0.01, ha="left", color=INK, fontsize=19, fontweight="bold")


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT / name)


def pick(df, **kw):
    for k, v in kw.items():
        df = df[np.isclose(df[k], v)] if isinstance(v, float) else df[df[k] == v]
    return df


# ---------------------------------------------------------------------------
# Regime classifier (seed means at t=0 and at the last generation)
# ---------------------------------------------------------------------------

def regime(g: pd.DataFrame) -> str:
    first = g[g.t == 0].mean(numeric_only=True)
    last = g[g.t == g.t.max()].mean(numeric_only=True)
    if last.h >= H_HIGH:
        return "hallucinating"
    if last.c < COLLAPSE_RATIO * first.c:  # lost over half of the true facts in its data
        return "collapse that keeps false facts" if last.h >= H_FALSE else "silent collapse"
    return "stable"


# ---------------------------------------------------------------------------
# Figure 1: three ways the loop fails (n = 800, lambda = 0)
# ---------------------------------------------------------------------------

def fig_regimes_time(sw: pd.DataFrame) -> None:
    base = pick(sw, n=800, lam=0.0, filt="none", gt_n1="raw")
    runs = [
        (pick(base, rule="good_turing", iff=0.0), S2, "with breadth (Good-Turing)"),
        (pick(base, rule="empirical", iff=0.0), S1, "no breadth, clean start"),
        (pick(base, rule="empirical", iff=0.05), S5, "no breadth, 5% false at start"),
    ]
    fig, ax = plt.subplots(1, 2, figsize=(15, 5.6))
    rho = 2000 / 20000
    for g, c, lab in runs:
        g = g.copy()
        g["c_rel"] = g.c / g.seed.map(g[g.t == 0].set_index("seed").c)
        band(ax[0], g, "h", c)
        band(ax[1], g, "c_rel", c, label=lab)
    ax[0].axhline(1 / (1 + rho), color=INK2, lw=1.2, ls=":")
    ax[0].text(30, 1 / (1 + rho) + 0.025, "theory limit 1/(1+ρ): forgets the source", color=INK2, fontsize=12, ha="right")
    ax[0].set(xlabel="generation", ylabel="share of output that is false (h)", ylim=(-0.02, 1.02))
    ax[1].set(xlabel="generation", ylabel="true facts in the data, vs generation 0", ylim=(-0.02, 1.02))
    ax[1].legend(loc="center right", fontsize=13)
    ax[0].set_title("hallucination", loc="left")
    ax[1].set_title("coverage of true facts", loc="left")
    title(fig, "Simulator, no fresh data: every learner loses true facts; breadth adds compounding falsehood,\n"
               "and a learner without breadth keeps, on average, whatever falsehood it started with")
    fig.tight_layout()
    save(fig, "poster_sim_regimes_time.png")


# ---------------------------------------------------------------------------
# Figure 2: regime maps over (lambda, n)
# ---------------------------------------------------------------------------

def fig_phase(sw: pd.DataFrame, acc: pd.DataFrame) -> None:
    panels = [
        ("Good-Turing, no fix", pick(sw, rule="good_turing", filt="none", iff=0.0, gt_n1="raw")),
        ("+ drop facts seen once (no breadth left)", pick(sw, rule="good_turing", filt="drop_singletons", iff=0.0, gt_n1="filtered")),
        ("+ fact-checker (catches 50%)", pick(sw, rule="good_turing", filt="fact_check", iff=0.0, gt_n1="filtered")),
        ("+ keep old data", pick(acc, rule="good_turing", iff=0.0)),
        ("no breadth, clean start", pick(sw, rule="empirical", filt="none", iff=0.0)),
        ("no breadth, 5% false at start", pick(sw, rule="empirical", filt="none", iff=0.05)),
    ]
    names = list(REGIMES)
    fig, axes = plt.subplots(2, 3, figsize=(18, 10.5), sharex=True, sharey=True)
    for ax, (lab, d) in zip(axes.flat, panels):
        lams, ns = sorted(d.lam.unique()), sorted(d.n.unique())
        grid = np.zeros((len(lams), len(ns)), dtype=int)
        for i, lam in enumerate(lams):
            for j, n in enumerate(ns):
                g = d[(d.lam == lam) & (d.n == n)]
                r = regime(g)
                grid[i, j] = names.index(r)
                if any(regime(gs) != r for _, gs in g.groupby("seed")):  # seeds disagree: borderline cell
                    ax.add_patch(matplotlib.patches.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, hatch="///",
                                                              edgecolor=SURF, lw=0, alpha=0.8))
                hT = g[g.t == g.t.max()].h.mean()
                ax.text(j, i, f"{hT:.2f}", ha="center", va="center", fontsize=11,
                        color="white" if r != "stable" else INK)
        cmap = matplotlib.colors.ListedColormap([REGIMES[k][0] for k in names])
        ax.imshow(grid, origin="lower", aspect="auto", cmap=cmap, vmin=-0.5, vmax=len(names) - 0.5)
        ax.set_xticks(range(len(ns)), ns)
        ax.set_yticks(range(len(lams)), lams)
        ax.grid(False)
        ax.set_title(lab, loc="left", fontsize=15)
    for ax in axes[1]:
        ax.set_xlabel("samples per generation n")
    for ax in axes[:, 0]:
        ax.set_ylabel("fresh-data fraction λ")
    handles = [matplotlib.patches.Patch(color=REGIMES[k][0], label=REGIMES[k][1]) for k in names]
    handles.append(matplotlib.patches.Patch(facecolor=INK2, hatch="///", edgecolor=SURF,
                                            label="hatched: the 5 seeds do not all agree (borderline)"))
    fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=14, bbox_to_anchor=(0.5, -0.12))
    title(fig, "Where each setting ends up after 30 generations (numbers: final hallucination h)")
    fig.tight_layout()
    save(fig, "poster_sim_phase.png")


# ---------------------------------------------------------------------------
# Figure 3: fresh data vs theory fixed point
# ---------------------------------------------------------------------------

def closure_h(lam: float, n: int, n_true: int, n_false: int, p: np.ndarray, valid_only: bool = False) -> float:
    """Mean-field fixed point h*(lambda) from Mohit's P3 (Prop. 2 + eq. 36). Sketched, not a theorem."""
    rho, eps = n_true / n_false, n / n_false
    delta, fstar = eps / (1 - eps), (1 - eps) / (1 - eps + rho)
    s = 1 - lam
    a = (1 - delta) * s * fstar
    kappa = 1 - a
    if lam == 0:
        m = 1 - eps  # flat regime, m* ~ 1 - eps
    elif a + s * np.exp(-s) > 1:  # supercritical: false singletons sustain themselves
        lo, hi = 0.0, 1.0  # solve y e^{-y} = kappa on (0, 1)
        for _ in range(100):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if mid * np.exp(-mid) < kappa else (lo, mid)
        m = 1 - lo / s
    else:  # subcritical: seeded by true singletons of fresh data
        g = s * np.exp(-s)
        tau = lam * float((p * np.exp(-lam * n * p)).sum())
        m = min(tau * (1 - g) / (1 - g - a), 1.0)
        if valid_only and m > 0.5:  # eq. (39)-(40) assume m small
            return float("nan")
    if valid_only and 0 < lam and a + s * np.exp(-s) > 1:
        return float("nan")  # below lambda*: closure ignores true singletons (P3 says lower closure)
    return fstar * m / (lam + (1 - lam) * m)


def fig_fresh_data(sw: pd.DataFrame) -> None:
    d = pick(sw, rule="good_turing", filt="none", iff=0.0, gt_n1="raw")
    last = d[d.t == d.t.max()]
    ns = sorted(d.n.unique())
    ramp = ["#9ec5f0", "#6aa6e6", "#2a78d6", "#1d58a3", "#123a6e"]  # one hue, light -> dark
    ranks = np.arange(1, 2001, dtype=float)
    p = ranks ** -1.1
    p /= p.sum()
    fig, ax = plt.subplots(figsize=(10, 6))
    lamgrid = np.linspace(0, 0.95, 60)
    for n, c in zip(ns, ramp):
        a = last[last.n == n].groupby("lam").h.agg(["mean", "std"])
        ax.errorbar(a.index, a["mean"], yerr=a["std"], color=c, marker="o", ms=8, mec=SURF, mew=2, lw=2.5, capsize=0)
        ax.plot(lamgrid, [closure_h(l, n, 2000, 20000, p, valid_only=True) for l in lamgrid], color=c, ls="--", lw=2)
        ax.annotate(f"n = {n}", (0.9, a["mean"].loc[0.9]), xytext=(8, 0), textcoords="offset points",
                    color=c, fontsize=12, fontweight="bold", va="center")
    ax.axhline(0.1, color=INK2, lw=1, ls=":")
    ax.text(0.98, 0.07, "h = 0.1", color=INK2, fontsize=12, ha="right")
    ax.plot([], [], color=INK2, marker="o", lw=2.5, label="simulator (mean ± sd, 5 seeds)")
    ax.plot([], [], color=INK2, ls="--", lw=1.5, label="theory: P3 mean-field closure (sketched)")
    gaps = []
    for n in ns:
        a = last[last.n == n].groupby("lam").h.mean()
        for lam, hv in a.items():
            cl = closure_h(lam, n, 2000, 20000, p, valid_only=True)
            if lam > 0 and not np.isnan(cl):
                gaps.append(hv - cl)
    ax.legend(loc="lower left", fontsize=12)
    ax.set(xlabel="fresh-data fraction λ", ylabel="hallucination after 30 generations", ylim=(0, 1), xlim=(-0.03, 1.05))
    title(fig, "Fresh data lowers hallucination but never below 0.1 (λ ≤ 0.9)")
    ax.set_title(f"dashed: theory closure, drawn above its threshold λ* where its small-m form applies;\n"
                 f"it is a lower estimate, {min(gaps):.2f} to {max(gaps):.2f} below the simulator",
                 loc="left", fontsize=12, fontweight="normal", color=INK2)
    fig.tight_layout()
    save(fig, "poster_sim_fresh_data.png")


# ---------------------------------------------------------------------------
# Figure 4: every fix has a cost (W3 world, t = 11 to match the GPT runs)
# ---------------------------------------------------------------------------

OFFSETS = {"no fix": (-14, 14, "right"), "fact-checker (catches 50%)": (12, 14, "left"),
           "drop facts seen once (no breadth left)": (12, -26, "left")}
FIXES = [  # (label, selector, color)
    ("no fix", dict(filt="none", lam=0.0, mode="replace"), S2),
    ("30% fresh real data", dict(filt="none", lam=0.3, mode="replace"), S1),
    ("drop facts seen once (no breadth left)", dict(filt="drop_singletons", lam=0.0, mode="replace", gt_n1="filtered"), S4),
    ("fact-checker (catches 50%)", dict(filt="fact_check", lam=0.0, mode="replace", gt_n1="filtered"), S3),
    ("keep old data (old facts never leave)", dict(filt="none", lam=0.0, mode="accumulate"), INK),
]


def fig_fixes(w3: pd.DataFrame, t_end: int = 11) -> None:
    gt = pick(w3, rule="good_turing")
    fig, ax = plt.subplots(figsize=(10, 6.2))
    for lab, sel, c in FIXES:
        d = pick(gt, **sel)
        d = d[d.t == t_end]
        x, y = d.h.mean(), d.c.mean()
        ax.errorbar(x, y, xerr=d.h.std(), yerr=d.c.std(), fmt="o", ms=14, color=c, mec=SURF, mew=2)
        dx, dy, ha = OFFSETS.get(lab, (12, 10, "left"))
        ax.annotate(lab, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=13, color=c,
                    fontweight="bold", ha=ha)
    c0 = pick(gt, filt="none", lam=0.0, mode="replace")
    c0 = c0[c0.t == 0].c.mean()
    ax.axhline(c0, color=INK2, lw=1.2, ls=":")
    ax.text(0.99, c0 + 0.015, "generation 0", color=INK2, fontsize=12, ha="right")
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="share of its facts that are false (lower is better)",
           ylabel="share of true facts still known (higher is better)")
    title(fig, f"Simulator in the GPT's world, generation {t_end}: every fix has a cost")
    fig.tight_layout()
    save(fig, "poster_sim_fixes.png")


# ---------------------------------------------------------------------------
# Figure 5: simulator vs GPT (same world)
# ---------------------------------------------------------------------------

def fig_vs_gpt(w3: pd.DataFrame) -> None:
    gpt = pd.read_csv(ROOT / "lm" / "summary" / "gpt_v2_all.csv")
    sim = pick(w3, filt="none", mode="replace")
    sim = sim[sim.t <= gpt.t.max()]
    fig, ax = plt.subplots(1, 2, figsize=(16, 5.8), sharey=True)
    pairs = [
        (ax[0], [(pick(sim, rule="good_turing", lam=0.0), "sim: Good-Turing", S2, "--"),
                 (gpt[gpt.setting == "conv_T1.5"], "GPT: T = 1.5", S2, "-"),
                 (gpt[gpt.setting == "early_T1"], "GPT: under-trained", S4, "-"),
                 (pick(sim, rule="empirical", lam=0.0), "sim: no breadth", S1, "--"),
                 (gpt[gpt.setting == "conv_T1"], "GPT: fully trained, T = 1", S1, "-")], "no fresh data"),
        (ax[1], [(pick(sim, rule="good_turing", lam=0.3), "sim: Good-Turing", S2, "--"),
                 (gpt[gpt.setting == "conv_T1.5_lam0.3"], "GPT: T = 1.5", S2, "-"),
                 (gpt[gpt.setting == "early_T1_lam0.3"], "GPT: under-trained", S4, "-")], "30% fresh data"),
    ]
    for a, lines, ttl in pairs:
        for g, lab, c, ls in lines:
            band(a, g, "h", c, label=lab, ls=ls)
        a.axhline(1 - 1 / 49, color=INK2, lw=1.2, ls=":")
        a.set(xlabel="generation", title=ttl)
        a.title.set_ha("left"); a.title.set_position((0, 1))
        a.legend(fontsize=12, loc="center right")
    ax[0].set_ylabel("share of output that is false (h)")
    ax[0].set_ylim(-0.02, 1.02)
    title(fig, "Same world, two learners: the simulator (full breadth) compounds fastest, the GPT follows the same shape\n"
               "(dashed: simulator, solid: tiny GPT from lm/)")
    fig.tight_layout()
    save(fig, "poster_sim_vs_gpt.png")


# ---------------------------------------------------------------------------
# Figure 6: simulator vs Mohit's one-step results
# ---------------------------------------------------------------------------

def fig_theory(sw: pd.DataFrame) -> None:
    d = pick(sw, rule="good_turing", filt="none", iff=0.0, gt_n1="raw").sort_values(["lam", "n", "seed", "t"])
    n_true, n_false = 2000, 20000
    rho = n_true / n_false
    d = d.copy()
    key = ["lam", "n", "seed"]
    for col in ("m", "h"):
        d[col + "_next"] = d.groupby(key)[col].shift(-1)
    d = d.dropna(subset=["m_next"])
    eps = d.n / n_false
    delta, fstar = eps / (1 - eps), (1 - eps) / (1 - eps + rho)
    G = (1 - delta) + (1 - d.m) * np.exp(-(1 - d.m))
    s = 1 - d.lam
    y = s * (1 - d.m)
    B = np.where(d.lam == 0, d.m * G, (1 - delta) * s * d.m * d.f_unseen + y * np.exp(-y) * d.mH)
    d["L"] = s * (1 - B) * d.h + fstar * B - 1.5 / d.n
    d["valid"] = fstar >= s * d.h

    ns = sorted(d.n.unique())
    ramp = ["#9ec5f0", "#6aa6e6", "#2a78d6", "#1d58a3", "#123a6e"]
    fig, ax = plt.subplots(1, 2, figsize=(16, 6.4))
    z = d[d.lam == 0].copy()
    z["G"] = G[d.lam == 0]
    hit_m = (z.m_next >= z.m * z.G).mean()
    miss = z[z.m_next < z.m * z.G]
    zmax = ((miss.m * miss.G - miss.m_next) / np.sqrt(miss.m_next / miss.n)).max()  # sd(m) <~ sqrt(m/n)
    sat = (miss.m > 0.9).sum()
    mm = np.linspace(0.01, 1, 100)
    for n, c in zip(ns, ramp):
        zn = z[z.n == n]
        ax[0].scatter(zn.m, zn.m_next / zn.m, s=14, color=c, alpha=0.5, lw=0)
        e = n / n_false
        ax[0].plot(mm, (1 - e / (1 - e)) + (1 - mm) * np.exp(-(1 - mm)), color=c, lw=2, ls="--", label=f"n = {n}")
    ax[0].axhline(1, color=INK2, lw=1, ls=":")
    ax[0].set(xlabel="singleton fraction m_t", ylabel="growth m_{t+1} / m_t", ylim=(0.6, 1.8))
    ax[0].set_title(f"missing mass grows (λ = 0): above its bound in {hit_m:.0%} of steps", loc="left", fontsize=15)
    ax[0].legend(fontsize=11, loc="upper right", title="dashed: theory bound G(m)", title_fontsize=11)

    v = d[d.valid]
    hit_h = (v.h_next >= v.L).mean()
    agg = v.groupby(["lam", "n", "t"])[["L", "h_next"]].mean().reset_index()
    for lam, c in zip([0.0, 0.3, 0.7], [S2, S1, S3]):
        g = agg[np.isclose(agg.lam, lam)]
        ax[1].scatter(g.L, g.h_next, s=30, color=c, alpha=0.7, lw=0, label=f"λ = {lam}")
    ax[1].plot([0, 1], [0, 1], color=INK2, lw=1.5, ls="--")
    ax[1].text(0.62, 0.55, "bound = measured", color=INK2, fontsize=12, rotation=33)
    ax[1].set(xlabel="theory lower bound L_t (Thm 5)", ylabel="measured h_{t+1} (mean of 5 seeds)", xlim=(0, 1), ylim=(0, 1))
    ax[1].set_title(f"one-step bound on h: holds in {hit_h:.1%} of {len(v):,} steps", loc="left", fontsize=15)
    ax[1].legend(fontsize=12, loc="lower right", title="shown: 3 of 7 λ values", title_fontsize=11)
    title(fig, "Simulator vs theory (P1-P2; the bounds hold in expectation, so single steps can fall below by noise)\n"
               f"misses: {len(miss)} of {len(z)} growth steps ({sat} at m > 0.9), {(v.h_next < v.L).sum()} of {len(v):,} h steps; "
               f"all within {zmax:.1f} sd of sampling noise")
    fig.tight_layout()
    save(fig, "poster_sim_theory.png")
    return d


# ---------------------------------------------------------------------------
# Figure 7 (report): long horizon and Zipf exponent
# ---------------------------------------------------------------------------

def fig_scaling(hz: pd.DataFrame, zp: pd.DataFrame) -> None:
    fig, ax = plt.subplots(1, 2, figsize=(16, 5.8))
    for lam, c in zip([0.0, 0.3, 0.7], [S2, S1, S3]):
        band(ax[0], pick(hz, rule="good_turing", lam=lam, iff=0.0), "h", c, label=f"Good-Turing, λ = {lam}")
    band(ax[0], pick(hz, rule="empirical", lam=0.0, iff=0.05), "h", S5, label="no breadth, 5% false at start, λ = 0")
    ax[0].set(xlabel="generation", ylabel="hallucination h", ylim=(-0.02, 1.02), title="100 generations (n = 800)")
    ax[0].title.set_ha("left"); ax[0].title.set_position((0, 1))
    ax[0].legend(fontsize=12, loc="upper right", bbox_to_anchor=(1, 0.75))
    last = zp[zp.t == zp.t.max()]
    for z, c in zip([0.7, 1.1, 1.3], [S4, S1, S5]):
        a = pick(last, rule="good_turing", zipf=z).groupby("lam").h.agg(["mean", "std"])
        ax[1].errorbar(a.index, a["mean"], yerr=a["std"], color=c, marker="o", ms=8, mec=SURF, mew=2, lw=2.5,
                       label=f"Zipf exponent {z}")
    ax[1].set(xlabel="fresh-data fraction λ", ylabel="hallucination after 30 generations", ylim=(0, 1),
              title="source shape (Good-Turing, n = 800)")
    ax[1].title.set_ha("left"); ax[1].title.set_position((0, 1))
    ax[1].legend(fontsize=12, loc="lower left")
    title(fig, "Scaling: more generations and a different source distribution")
    fig.tight_layout()
    save(fig, "poster_sim_scaling.png")


def main() -> None:
    sw, acc, w3 = load(RES / "sweep"), load(RES / "accumulate"), load(RES / "w3match")
    hz, zp = load(RES / "horizon"), load(RES / "zipf")
    only = set(sys.argv[1:])
    figs = {
        "regimes": lambda: fig_regimes_time(sw), "phase": lambda: fig_phase(sw, acc),
        "fresh": lambda: fig_fresh_data(sw), "fixes": lambda: fig_fixes(w3), "gpt": lambda: fig_vs_gpt(w3),
        "theory": lambda: fig_theory(sw), "scaling": lambda: fig_scaling(hz, zp),
    }
    for k, f in figs.items():
        if not only or k in only:
            f()


if __name__ == "__main__":
    main()
