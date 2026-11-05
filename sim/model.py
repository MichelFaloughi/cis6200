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
    # n1 and n_raw come from the raw sample, before any filter (shared/model.md).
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


FILTERS = {
    "none": filter_none,
    "drop_singletons": filter_drop_singletons,
}


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def metrics(q: np.ndarray, counts: np.ndarray, n: int, U: Universe, top_k: int = 20, raw: np.ndarray | None = None) -> dict:
    # counts: training sample after the filter; raw: sample before the filter (defaults to counts)
    raw = counts if raw is None else raw
    support = q > 0
    # top-k items of q by mass, restricted to the support so zero-mass items never count
    k = min(top_k, int(support.sum()))
    top = np.argsort(-q, kind="stable")[:k]
    qs = q[support]
    entropy = float(-(qs * np.log(qs)).sum())
    return {
        "h": float(q[~U.is_true].sum()),
        "c": float((support & U.is_true).sum() / U.n_true),
        "m": float((raw == 1).sum() / n),
        "support_size": int(support.sum()),
        "n_false_in_sample": int(counts[~U.is_true].sum()),
        "false_top_k": float((~U.is_true[top]).mean()) if k > 0 else float("nan"),
        "entropy": entropy,
        "eff_support": float(np.exp(entropy)),
        "false_mass_ge2": float(raw[~U.is_true & (raw >= 2)].sum() / n),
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
) -> list[dict]:
    rng = U.rng
    rule_fn = RULES[rule]
    filt_fn = FILTERS[filt]
    rule_kwargs = rule_kwargs or {}

    def train(raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        # N1 is taken from the raw sample; the filter only changes p_hat
        counts = filt_fn(raw)
        n1 = int((raw == 1).sum())
        return counts, rule_fn(counts, counts.sum(), n1=n1, n_raw=n, **rule_kwargs)

    # generation 0: n draws from p, with a fraction init_false_frac replaced by uniform draws from H
    n_false0 = int(round(init_false_frac * n))
    draws = rng.choice(U.size, size=n - n_false0, p=U.p)
    if n_false0 > 0:
        draws = np.concatenate([draws, rng.integers(U.n_true, U.size, size=n_false0)])
    raw = np.bincount(draws, minlength=U.size)
    counts, q = train(raw)
    rows = [{"t": 0, **metrics(q, counts, n, U, top_k, raw)}]

    for t in range(1, generations + 1):
        n_fresh = rng.binomial(n, lam)
        fresh = rng.choice(U.size, size=n_fresh, p=U.p)
        synth = rng.choice(U.size, size=n - n_fresh, p=q)
        raw = np.bincount(np.concatenate([fresh, synth]), minlength=U.size)
        counts, q = train(raw)
        rows.append({"t": t, **metrics(q, counts, n, U, top_k, raw)})

    return rows
