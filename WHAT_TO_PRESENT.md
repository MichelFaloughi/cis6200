# What to present (running log)

Target: **poster session Thu 2026-12-03** (group 5). Poster PDF (36x24 in) due **Wed 2026-12-02, 8 AM**. Final report due Mon 2026-12-14.
Keep this short; move stale items to the bottom.

## The question (say this first)

Does training a model on its own output make it hallucinate more, and what decides it? (Think of a social feed where posts are written by models trained on the feed.) We show hallucination *increases*, and we find which property of the learner drives it. We use a synthetic factoid world because there every output can be checked as true or false exactly, at every generation, which real text does not allow.

## The story in three lines

1. **Breadth is the switch.** A learner that reserves probability for unseen facts (Good-Turing) compounds falsehood until its output is as false as a uniform guess over all facts, 1/(1+ρ): it has forgotten its source. A learner without breadth never invents falsehood (by construction), but it forgets true facts and keeps, on average, any falsehood it started with.
2. **No fix gets both back.** Dropping rare facts and fact-checking cut hallucination but leave few true facts in the data; fresh data keeps more facts but leaves hallucination high; keeping old data comes closest to both.
3. **Theory, simulator and a real (tiny) GPT agree on the shape.** The simulator sits on or above the theory's one-step bounds (up to sampling noise), and in the GPT's own world it follows the same curves as the GPT, faster.

## W2 (simulator) results, 2026-11-30

All numbers from `results/` (configs in `sim/configs/`, 5 seeds, 30 generations unless noted). Figures in `sim/figures/`.

- **Compounding** (`poster_sim_regimes_time.png`, `poster_sim_fresh_data.png`): at λ = 0 Good-Turing reaches h = 0.91 = 1/(1+ρ) within 4 to 7 generations (later for larger n). Fresh data never gets terminal h below 0.1 for λ ≤ 0.9: at λ = 0.5 it is 0.43 (n = 3200) to 0.69 (n = 200), at λ = 0.9 it is 0.14 to 0.42.
- **Four regimes** (`poster_sim_phase.png`; definitions in `shared/model.md`): stable, hallucinating (h ≥ 0.1), silent collapse, collapse that keeps false facts. The last one appears when generation 0 has 5% false facts and there is no breadth and no fresh data: the data collapses while h ends at 0.02 to 0.08 on average. False facts drift like any other fact: across seeds they die out in some runs and rise above 0.1 in others. Fresh data (λ ≥ 0.1) brings h to 0. Cells where the 5 seeds disagree are hatched; each sits at a threshold (coverage ratio 0.48 to 0.53, h near 0.1 under keep-old-data, or the seeded drift above).
- **Fixes** (`poster_sim_fixes.png`, simulator in the GPT's world, generation 11; share of true facts in the data is 50% at generation 0): no fix h = 0.98 with 4% of true facts left; 30% fresh data 0.84 with 31%; fact-checker 0.29 with 14%; drop facts seen once 0.00 (by construction: no breadth left) with 9%; keep old data 0.16 with 51% (old facts never leave the pool, so this cannot drop).
- **Keep old data across (λ, n)**: at λ = 0, terminal h is 0.15 (n = 3200) to 0.44 (n = 200), against 0.91 when data is replaced. Getting h below 0.1 needs λ ≥ 0.2 at n = 3200, λ ≥ 0.5 at n = 1600, λ ≥ 0.7 at n = 400 to 800, λ ≥ 0.9 at n = 200.
- **vs theory** (`poster_sim_theory.png`): both are bounds in expectation, compared with single simulated steps. The one-step lower bound on h (Thm 5) holds in 4,619 of 4,623 steps; missing mass grows at least as fast as its bound m·G(m), G ≈ 1.37 for small m (Thm 1), in 657 of 750 steps (89 of the 93 misses at m > 0.9). Every miss is within 0.6 sd of sampling noise. The sketched fixed-point closure (P3) is a lower estimate: where it applies (above its threshold λ*), it is 0.01 to 0.22 below the simulator, the largest gaps at n = 3200, where n/|H| = 0.16 is not small as the notes assume. Below λ* it predicts a sharp drop that the simulator does not show.
- **vs GPT** (`poster_sim_vs_gpt.png`): same world as lm/ (ρ ≈ 0.02, n = 2000). Simulator Good-Turing reaches 0.98 by generation 6; GPT at T = 1.5 reaches 0.92 by generation 11. Same shape, slower in the GPT (it has only partial breadth).
- **Scaling** (`poster_sim_scaling.png`): nothing changes between generation 30 and 100 (λ = 0.3: 0.81 then 0.82). A steeper source tail helps fresh data: at λ = 0.5, h = 0.78 / 0.59 / 0.46 for Zipf 0.7 / 1.1 / 1.3.
- **Not a finding**: the empirical rule from a clean start has h = 0 by construction (checked exactly in `sim/checks.py`).

## Answers to the midterm audience questions

- *How does it scale with generations?* At n = 800 it settles within about 5 to 10 generations and stays there through 100.
- *A changed distribution?* The endpoint without fresh data does not depend on the tail; with fresh data, longer tails hallucinate more (more rare facts, so more singletons, so more breadth).
- *Real-world data?* The GPT runs (lm/) show the same shape; varied phrasing makes it worse (W3 finding 11).
- *If we already have p, why train q on it?* In the loop, the next model only sees samples, mostly from the previous model. p is what the world knows; q is what gets published and re-used.

## Decisions for the team

1. Poster uses filters with the generator fit to what is left (theory's F, gt_n1 = filtered). The Nov 5 variant (reserve computed before filtering) is kept as an ablation in the report.
2. Mohit is away until Wed morning: his P0 to P5 summary (notes, section VII) goes on the poster as the theory panel.

## Done / stale

- 2026-11-05: check-in. Sweep over (λ, n); singleton filter variants; seeded false facts; first m growth table (ratios 1.4 to 1.5 while m < 0.3, consistent with Thm 1's lower bound G ≈ 1.37).
- 2026-11-02: repo scaffolded, simulator baseline runs.
