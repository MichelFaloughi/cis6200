"""Factoid-universe recursive training simulator.

Everything here mirrors shared/model.md. If the two disagree, model.md wins.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Universe:
    """Finite universe U = L* ∪ H with a long-tailed source p on L*."""

    n_true: int
    n_false: int
    zipf_s: float
    rng: np.random.Generator

    size: int = field(init=False)
    p: np.ndarray = field(init=False)  # source on U (zero on H)
    is_true: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        self.size = self.n_true + self.n_false
        ranks = np.arange(1, self.n_true + 1, dtype=float)
        w = ranks ** (-self.zipf_s)
        self.p = np.zeros(self.size)
        self.p[: self.n_true] = w / w.sum()
        self.is_true = np.zeros(self.size, dtype=bool)
        self.is_true[: self.n_true] = True

    @property
    def rho(self) -> float:
        return self.n_true / self.n_false


# ---------------------------------------------------------------------------
# Generator rules: sample counts -> distribution q on U
# ---------------------------------------------------------------------------

def rule_empirical(counts: np.ndarray, n: int, **_) -> np.ndarray:
    return counts / n


def rule_good_turing(counts: np.ndarray, n: int, n1: int | None = None, n_raw: int | None = None, **_) -> np.ndarray:
    # n1 and n_raw come from the sample chosen by run(gt_n1=...): raw (default) or filtered.
    # counts may be filtered; p_hat = counts / n uses the filtered total.
    if n1 is None:
        n1, n_raw = int((counts == 1).sum()), n
    m = n1 / n_raw
    unseen = counts == 0
    q = (1.0 - m) * counts / n
    k = int(unseen.sum())
    if k > 0 and m > 0:
        q[unseen] = m / k
    return q / q.sum()


def rule_add_alpha(counts: np.ndarray, n: int, alpha: float = 0.01, **_) -> np.ndarray:
    q = counts + alpha
    return q / q.sum()


RULES = {
    "empirical": rule_empirical,
    "good_turing": rule_good_turing,
    "add_alpha": rule_add_alpha,
}


# ---------------------------------------------------------------------------
# Filters: sample counts -> filtered counts (applied before the rule)
# ---------------------------------------------------------------------------

def filter_none(counts: np.ndarray, **_) -> np.ndarray:
    return counts


def filter_drop_singletons(counts: np.ndarray, **_) -> np.ndarray:
    out = counts.copy()
    out[out == 1] = 0
    return out


def filter_fact_check(counts: np.ndarray, U: Universe, rng: np.random.Generator, catch: float = 0.5, **_) -> np.ndarray:
    """Oracle fact-checker: each false draw is removed independently with probability `catch`."""
    out = counts.copy()
    false = ~U.is_true
    out[false] = out[false] - rng.binomial(out[false], catch)
    return out


FILTERS = {
    "none": filter_none,
    "drop_singletons": filter_drop_singletons,
    "fact_check": filter_fact_check,
}


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def metrics(q: np.ndarray, counts: np.ndarray, n: int, U: Universe, top_k: int = 20, raw: np.ndarray | None = None) -> dict:
    """Per-generation metrics (definitions in shared/model.md).

    counts: training sample after the filter; raw: sample before the filter (defaults to counts);
    n: size of the raw training sample (n per generation, or the pooled size under accumulate).
    """
    raw = counts if raw is None else raw
    support = q > 0
    seen = counts > 0  # S_t: items the model has evidence for
    # top-k items of q by mass, restricted to the support so zero-mass items never count
    k = min(top_k, int(support.sum()))
    top = np.argsort(-q, kind="stable")[:k]
    qs = q[support]
    entropy = float(-(qs * np.log(qs)).sum())
    false = ~U.is_true
    ps = counts[seen] / counts.sum() if counts.sum() > 0 else np.ones(1)
    eff_sample = float(np.exp(-(ps * np.log(ps)).sum()))  # effective number of distinct training facts
    phi = float(raw[false].sum() / n)
    ge2 = float(raw[false & (raw >= 2)].sum() / n)
    unseen = ~seen
    return {
        "h": float(q[false].sum()),
        "c": float((seen & U.is_true).sum() / U.n_true),
        "c_supp": float((support & U.is_true).sum() / U.n_true),
        "m": float((raw == 1).sum() / n),
        "mH": float(((raw == 1) & false).sum() / n),
        "phi": phi,
        "f_unseen": float((unseen & false).sum() / max(int(unseen.sum()), 1)),
        "support_size": int(support.sum()),
        "n_false_in_sample": int(counts[false].sum()),
        "false_top_k": float(false[top].mean()) if k > 0 else float("nan"),
        "entropy": entropy,
        "eff_support": float(np.exp(entropy)),
        "eff_support_sample": eff_sample,
        "false_mass_ge2": ge2,
        "false_repeated_frac": ge2 / phi if phi > 0 else float("nan"),
    }


# ---------------------------------------------------------------------------
# One run
# ---------------------------------------------------------------------------

def run(
    U: Universe,
    n: int,
    lam: float,
    rule: str,
    generations: int,
    filt: str = "none",
    rule_kwargs: dict | None = None,
    top_k: int = 20,
    init_false_frac: float = 0.0,
    mode: str = "replace",
    gt_n1: str = "raw",
    filter_kwargs: dict | None = None,
) -> list[dict]:
    """mode: "replace" trains generation t on its own n draws; "accumulate" on all draws so far.
    gt_n1: "raw" takes N1 from the sample before the filter, "filtered" from the filtered sample
    (then drop_singletons forces the Good-Turing reserve to 0, as in theory P5)."""
    assert mode in ("replace", "accumulate") and gt_n1 in ("raw", "filtered")
    if mode == "accumulate" and filt == "fact_check":
        raise NotImplementedError("fact_check is applied per draw; not defined on an accumulated pool")
    rng = U.rng
    rule_fn = RULES[rule]
    filt_fn = FILTERS[filt]
    rule_kwargs = rule_kwargs or {}
    filter_kwargs = filter_kwargs or {}

    def train(raw: np.ndarray, n_raw: int) -> tuple[np.ndarray, np.ndarray]:
        counts = filt_fn(raw, U=U, rng=rng, **filter_kwargs)
        if counts.sum() == 0:  # filter removed everything: nothing to learn from, fall back to uniform
            return counts, np.full(U.size, 1.0 / U.size)
        src = raw if gt_n1 == "raw" else counts
        n1, n_src = int((src == 1).sum()), (n_raw if gt_n1 == "raw" else int(counts.sum()))
        return counts, rule_fn(counts, counts.sum(), n1=n1, n_raw=n_src, **rule_kwargs)

    # generation 0: n draws from p, with a fraction init_false_frac replaced by uniform draws from H
    n_false0 = int(round(init_false_frac * n))
    draws = rng.choice(U.size, size=n - n_false0, p=U.p)
    if n_false0 > 0:
        draws = np.concatenate([draws, rng.integers(U.n_true, U.size, size=n_false0)])
    raw = np.bincount(draws, minlength=U.size)
    counts, q = train(raw, n)
    rows = [{"t": 0, **metrics(q, counts, n, U, top_k, raw)}]
    pool = raw

    for t in range(1, generations + 1):
        n_fresh = rng.binomial(n, lam)
        fresh = rng.choice(U.size, size=n_fresh, p=U.p)
        synth = rng.choice(U.size, size=n - n_fresh, p=q)
        raw = np.bincount(np.concatenate([fresh, synth]), minlength=U.size)
        if mode == "accumulate":
            pool = pool + raw
            raw = pool
        n_raw = int(raw.sum())
        counts, q = train(raw, n_raw)
        rows.append({"t": t, **metrics(q, counts, n_raw, U, top_k, raw)})

    return rows
