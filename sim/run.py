"""Run sweeps from a YAML config and write one CSV per grid point to results/<name>/.

Usage:
    python sim/run.py --config sim/configs/default.yaml
"""
from __future__ import annotations

import argparse
import csv
import itertools
from pathlib import Path

import numpy as np
import yaml

from model import Universe, run


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    out = Path("results") / cfg["name"]
    out.mkdir(parents=True, exist_ok=True)

    def as_list(key, default):
        v = cfg.get(key, default)
        return v if isinstance(v, list) else [v]

    # Optional axes. A non-default value adds a suffix to the CSV name (parsed by plots.load).
    zipfs = as_list("zipf_s", 1.1)
    iffs = as_list("init_false_frac", 0.0)
    modes = as_list("mode", "replace")
    n1s = as_list("gt_n1", "raw")
    grid = itertools.product(cfg["rules"], cfg["lambdas"], cfg["ns"], cfg["filters"], iffs, modes, n1s, zipfs)
    for rule, lam, n, filt, iff, mode, gt_n1, zipf_s in grid:
        if mode == "accumulate" and filt == "fact_check":
            continue
        if gt_n1 == "filtered" and (filt == "none" or rule != "good_turing"):
            continue  # identical to gt_n1=raw
        suffix = f"_iff{iff}" if iff > 0 else ""
        suffix += "_acc" if mode == "accumulate" else ""
        suffix += "_n1f" if gt_n1 == "filtered" else ""
        suffix += f"_z{zipf_s}" if isinstance(cfg.get("zipf_s"), list) else ""
        path = out / f"{rule}_lam{lam}_n{n}_{filt}{suffix}.csv"
        with path.open("w", newline="") as f:
            writer = None
            for seed in range(cfg["seeds"]):
                rng = np.random.default_rng(seed)
                U = Universe(cfg["n_true"], cfg["n_false"], zipf_s, rng)
                rows = run(
                    U, n, lam, rule, cfg["generations"], filt,
                    cfg.get("rule_kwargs", {}).get(rule), cfg.get("top_k", 20), iff,
                    mode=mode, gt_n1=gt_n1, filter_kwargs=cfg.get("filter_kwargs", {}).get(filt),
                )
                for r in rows:
                    r = {"seed": seed, **r}
                    if writer is None:
                        writer = csv.DictWriter(f, fieldnames=r.keys())
                        writer.writeheader()
                    writer.writerow(r)
        print("wrote", path)


if __name__ == "__main__":
    main()
