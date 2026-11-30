# What to present (running log)

Target: **poster session Thu 2026-12-03** (group 5). Poster PDF (36x24 in) due **Wed 2026-12-02, 8 AM**. Final report due Mon 2026-12-14.
Keep this short; move stale items to the bottom.

## The question (say this first)

Does training a model on its own output make it hallucinate more, and what decides it? (Think of a social feed where posts are written by models trained on the feed.) We show hallucination *increases*, and we find which property of the learner drives it. The synthetic factoid world is there because it is the only setting where every output can be checked as true or false exactly, at every generation.

## The story in three lines

1. **Breadth is the switch.** A learner that reserves probability for unseen facts (Good-Turing) compounds falsehood toward the all-false limit 1/(1+ρ). A learner without breadth never invents falsehood but forgets true facts, and keeps any falsehood it started with.
2. **Fixes trade one failure for another.** Fresh data, fact-checking and dropping rare facts lower hallucination only by giving up coverage of true facts. Keeping old data is the best single fix.
3. **Theory, simulator and a real (tiny) GPT agree on the shape.** The simulator satisfies the theory's one-step bounds, and in the GPT's own world it is the fast, full-breadth version of the GPT curves.

## W2 (simulator) results, 2026-11-30

All numbers from `results/` (configs in `sim/configs/`, 5 seeds, 30 generations unless noted). Figures in `sim/figures/`.

- **Compounding** (`poster_sim_regimes_time.png`, `poster_sim_fresh_data.png`): Good-Turing reaches h = 0.91 = 1/(1+ρ) by generation 5 at λ = 0. Fresh data never gets terminal h below 0.1 for λ ≤ 0.9: at λ = 0.5 it is 0.43 (n = 3200) to 0.69 (n = 200), at λ = 0.9 it is 0.14 to 0.42.
- **Four regimes** (`poster_sim_phase.png`): stable, hallucinating (h ≥ 0.1), silent collapse, collapse onto false facts. The last one appears when generation 0 has 5% false facts and there is no breadth and no fresh data: h stays at 0.02 to 0.08 while the data collapses. Any fresh data (λ ≥ 0.1) washes it out.
- **Fixes** (`poster_sim_fixes.png`, simulator in the GPT's world, generation 11): no fix h = 0.98; 30% fresh data 0.84; fact-checker 0.29; drop facts seen once 0.00 but only 9% of true facts left in the data (generation 0: 50%); keep old data 0.16 with 51% of true facts kept.
- **Keep old data across (λ, n)**: h at λ = 0 drops from 0.91 to 0.15 to 0.44; it is below 0.1 for λ ≥ 0.2 at n = 3200 and for λ ≥ 0.7 at n ≥ 400.
- **vs theory** (`poster_sim_theory.png`): the one-step lower bound on h (Thm 5) holds in 99.9% of 4,623 simulated steps; missing mass grows at least as fast as the bound G(m) ≈ 1.37 (Thm 1) in 88% of steps, the misses all near saturation (m > 0.9) and within noise. The sketched fixed-point formula (P3) matches the simulator for λ ≥ 0.5 but not near its predicted threshold λ*, where the simulator shows no sharp drop.
- **vs GPT** (`poster_sim_vs_gpt.png`): same world as lm/ (ρ ≈ 0.02, n = 2000). Simulator Good-Turing reaches 0.98 by generation 6; GPT at T = 1.5 reaches 0.92 by generation 11. Same shape, slower in the GPT (it has only partial breadth).
- **Scaling** (`poster_sim_scaling.png`): nothing changes between generation 30 and 100 (λ = 0.3: 0.81 then 0.82). A steeper source tail helps fresh data: at λ = 0.5, h = 0.78 / 0.59 / 0.46 for Zipf 0.7 / 1.1 / 1.3.
- **Not a finding**: the empirical rule from a clean start has h = 0 by construction (checked exactly in `sim/checks.py`).

## Answers to the midterm audience questions

- *How does it scale with generations?* It settles within about 5 to 10 generations and stays there through 100.
- *A changed distribution?* The endpoint without fresh data does not depend on the tail; with fresh data, longer tails hallucinate more (more rare facts, so more singletons, so more breadth).
- *Real-world data?* The GPT runs (lm/) show the same shape; varied phrasing makes it worse (W3 finding 11).
- *If we already have p, why train q on it?* In the loop, the next model only sees samples, mostly from the previous model. p is what the world knows; q is what gets published and re-used.

## Decisions for the team

1. Poster uses filters with the generator fit to what is left (theory's F, gt_n1 = filtered). The Nov 5 variant (reserve computed before filtering) is kept as an ablation in the report.
2. Mohit is away until Wed morning: his P0 to P5 summary (notes, section VII) goes on the poster as the theory panel.

## Done / stale

- 2026-11-05: check-in. Sweep over (λ, n); singleton filter variants; seeded false facts; first m growth table (ratios 1.4 to 1.5 while m < 0.3, now explained by Thm 1's bound G ≈ 1.37).
- 2026-11-02: repo scaffolded, simulator baseline runs.
