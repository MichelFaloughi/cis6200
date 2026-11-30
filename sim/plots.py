"""Plot trajectories and a terminal-h phase diagram from a results directory.

Usage:
    python sim/plots.py results/default
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

PAT = re.compile(
    r"(?P<rule>[a-z_]+?)_lam(?P<lam>[\d.]+)_n(?P<n>\d+)_(?P<filt>[a-z_]+?)"
    r"(?:_iff(?P<iff>[\d.]+))?(?P<acc>_acc)?(?P<n1f>_n1f)?(?:_z(?P<z>[\d.]+))?\.csv"
)


def load(results: Path) -> pd.DataFrame:
    frames = []
    for p in results.glob("*.csv"):
        m = PAT.match(p.name)
        if not m:
            continue
        df = pd.read_csv(p)
        df["rule"] = m["rule"]
        df["lam"] = float(m["lam"])
        df["n"] = int(m["n"])
        df["filt"] = m["filt"]
        df["iff"] = float(m["iff"] or 0.0)
        df["mode"] = "accumulate" if m["acc"] else "replace"
        df["gt_n1"] = "filtered" if m["n1f"] else "raw"
        df["zipf"] = float(m["z"]) if m["z"] else float("nan")
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def trajectories(df: pd.DataFrame, out: Path) -> None:
    sub = df[(df.lam == 0.0) & (df.filt == "none")]
    n0 = sub.n.min()
    sub = sub[sub.n == n0]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
    for key, ax, label in zip(["h", "c", "m"], axes, ["hallucination mass h_t", "coverage c_t", "monofact rate m_t"]):
        for rule, g in sub.groupby("rule"):
            agg = g.groupby("t")[key].agg(["mean", "std"])
            ax.plot(agg.index, agg["mean"], label=rule)
            ax.fill_between(agg.index, agg["mean"] - agg["std"], agg["mean"] + agg["std"], alpha=0.2)
        ax.set_xlabel("generation t")
        ax.set_title(label)
    axes[0].legend()
    fig.suptitle(f"λ=0, n={n0}, no filter")
    fig.tight_layout()
    fig.savefig(out / "trajectories.png", dpi=150)


def false_top_k(df: pd.DataFrame, out: Path) -> None:
    sub = df[(df.lam == 0.0) & (df.filt == "none")]
    n0 = sub.n.min()
    sub = sub[sub.n == n0]
    fig, ax = plt.subplots(figsize=(5, 3.5))
    for rule, g in sub.groupby("rule"):
        agg = g.groupby("t")["false_top_k"].agg(["mean", "std"])
        ax.plot(agg.index, agg["mean"], label=rule)
        ax.fill_between(agg.index, agg["mean"] - agg["std"], agg["mean"] + agg["std"], alpha=0.2)
    ax.set_xlabel("generation t")
    ax.set_ylabel("fraction of top-k items that are false")
    ax.set_title(f"false_top_k, λ=0, n={n0}, no filter")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "false_top_k.png", dpi=150)


def h_vs_c(df: pd.DataFrame, out: Path) -> None:
    sub = df[df.lam == 0.0]
    n0 = sub.n.min()
    sub = sub[sub.n == n0]
    fig, ax = plt.subplots(figsize=(5, 4))
    for (rule, filt), g in sub.groupby(["rule", "filt"]):
        agg = g.groupby("t")[["c", "h"]].mean()
        ax.plot(agg["c"], agg["h"], marker="o", ms=3, ls="-" if filt == "none" else "--", label=f"{rule}, {filt}")
    ax.set_xlabel("coverage c_t")
    ax.set_ylabel("hallucination mass h_t")
    ax.set_title(f"h vs c per generation, λ=0, n={n0}")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "h_vs_c.png", dpi=150)


def seeded_false(df: pd.DataFrame, out: Path) -> None:
    """h_t and false_mass_ge2 over t when generation 0 contains seeded false facts."""
    sub = df[df.iff > 0]
    lams = sorted(sub.lam.unique())
    fig, axes = plt.subplots(len(lams), 2, figsize=(10, 3.5 * len(lams)), squeeze=False)
    colors = dict(zip(sorted(sub.iff.unique()), ["C0", "C1", "C2", "C3"]))
    for row, lam in zip(axes, lams):
        for (rule, iff), g in sub[sub.lam == lam].groupby(["rule", "iff"]):
            for ax, key in zip(row, ["h", "false_mass_ge2"]):
                agg = g.groupby("t")[key].agg(["mean", "std"])
                ls = "-" if rule == "good_turing" else "--"
                ax.plot(agg.index, agg["mean"], ls=ls, color=colors[iff], label=f"{rule}, init_false_frac={iff}")
                ax.fill_between(agg.index, agg["mean"] - agg["std"], agg["mean"] + agg["std"], color=colors[iff], alpha=0.15)
        row[0].set_title(f"hallucination mass h_t, λ={lam}")
        row[1].set_title(f"sample mass on false facts with count ≥ 2, λ={lam}")
        for ax in row:
            ax.set_xlabel("generation t")
    axes[0][0].legend(fontsize=7)
    fig.suptitle(f"seeded false facts in generation 0, n={sub.n.iloc[0]}")
    fig.tight_layout()
    fig.savefig(out / "seeded_false.png", dpi=150)


def phase_diagram(df: pd.DataFrame, out: Path, rule: str = "good_turing", filt: str = "none") -> None:
    sub = df[(df.rule == rule) & (df.filt == filt)]
    last = sub[sub.t == sub.t.max()]
    piv = last.groupby(["lam", "n"])["h"].mean().unstack("n")
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(piv.values, origin="lower", aspect="auto", vmin=0, vmax=1)
    ax.set_xticks(range(len(piv.columns)), piv.columns)
    ax.set_yticks(range(len(piv.index)), piv.index)
    ax.set_xlabel("n")
    ax.set_ylabel("λ (fresh fraction)")
    ax.set_title(f"terminal h, rule={rule}" + ("" if filt == "none" else f", filter={filt}"))
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    suffix = "" if filt == "none" else f"_{filt}"
    fig.savefig(out / f"phase_{rule}{suffix}.png", dpi=150)


if __name__ == "__main__":
    results = Path(sys.argv[1])
    df = load(results)
    if (df.iff > 0).any():
        seeded_false(df, results)
    # exploratory figures below use the base setting: replace, no seeding, N1 from the raw sample
    df = df[(df.iff == 0) & (df["mode"] == "replace") & (df.gt_n1 == "raw")]
    if df.empty:
        print("wrote figures to", results)
        sys.exit()
    trajectories(df, results)
    phase_diagram(df, results)
    false_top_k(df, results)
    h_vs_c(df, results)
    if "drop_singletons" in set(df.filt):
        phase_diagram(df, results, filt="drop_singletons")
    print("wrote figures to", results)
