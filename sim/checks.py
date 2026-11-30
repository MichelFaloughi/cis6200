"""Exact checks of the simulator against identities in Mohit's theory notes (P1, P5).

Usage:
    python sim/checks.py

Each check runs a short simulation and asserts an identity that must hold on every sample,
not just on average. A failure means a bug in model.py (or a mismatch with shared/model.md).
"""
from __future__ import annotations

import numpy as np

from model import Universe, run

TOL = 1e-9


def sim(rule, filt="none", lam=0.0, n=400, gens=15, seed=0, **kw):
    U = Universe(2000, 20000, 1.1, np.random.default_rng(seed))
    return run(U, n, lam, rule, gens, filt, **kw)


def check(name, ok):
    print(("PASS " if ok else "FAIL ") + name)
    return ok


def main() -> None:
    results = []
    for lam in (0.0, 0.3):
        for iff in (0.0, 0.05):
            tag = f"(lambda={lam}, init_false_frac={iff})"

            # Lemma 4: Good-Turing hallucination splits exactly into inherited + new
            rows = sim("good_turing", lam=lam, init_false_frac=iff)
            results.append(check(f"Lemma 4  h = (1-m)phi + m f, good_turing {tag}",
                                 all(abs(r["h"] - ((1 - r["m"]) * r["phi"] + r["m"] * r["f_unseen"])) < TOL for r in rows)))

            # Prop 4: empirical generator copies the sample's false fraction
            rows = sim("empirical", lam=lam, init_false_frac=iff)
            results.append(check(f"Prop 4   h_E = phi, empirical {tag}",
                                 all(abs(r["h"] - r["phi"]) < TOL for r in rows)))

            # Prop 4: singleton filter with the reserve taken from the filtered sample (theory's F)
            rows = sim("good_turing", "drop_singletons", lam=lam, init_false_frac=iff, gt_n1="filtered")
            results.append(check(f"Prop 4   h_F = (phi - mH)/(1 - m), filter F {tag}",
                                 all(abs(r["h"] - (r["phi"] - r["mH"]) / (1 - r["m"])) < TOL for r in rows)))

    # Clean start, no breadth: hallucination is exactly 0 forever (sanity check; Prop 5)
    for rule, filt, kw in [("empirical", "none", {}), ("good_turing", "drop_singletons", {"gt_n1": "filtered"})]:
        for lam in (0.0, 0.5):
            rows = sim(rule, filt, lam=lam, **kw)
            results.append(check(f"no breadth => h = 0 from a clean start, {rule}/{filt} (lambda={lam})",
                                 all(r["h"] == 0 for r in rows)))

    # Prop 5: at lambda = 0 the filter's support can only shrink
    rows = sim("good_turing", "drop_singletons", gt_n1="filtered", gens=20)
    sizes = [r["support_size"] for r in rows]
    results.append(check("Prop 5   support nonincreasing, filter F (lambda=0)",
                         all(b <= a for a, b in zip(sizes, sizes[1:]))))

    print(f"\n{sum(results)}/{len(results)} checks passed")
    raise SystemExit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
