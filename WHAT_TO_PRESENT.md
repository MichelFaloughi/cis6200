# What to present (running log)

Target: Thursday 2026-11-05 check-in. Keep this short; move stale items to the bottom.

## The one-slide story

Breadth is the switch. With breadth (Good-Turing rule), hallucination mass h_t compounds toward 1−ρ. Without breadth (empirical rule), h_t ≡ 0 but coverage of rare truths drifts to zero (Wright-Fisher). Fresh data λ slows the first but does not stop it: in the sweep (n from 200 to 3200, 30 generations, 5 seeds), terminal h under Good-Turing never drops below 0.1 for any λ up to 0.9. At λ=0.5 it is 0.43 to 0.70, and at λ=0.9 it is still 0.14 (n=3200) to 0.42 (n=200).

## Evidence so far

### 2026-11-02, smoke run (toy scale: |L*|=200, |H|=2000, ρ=0.1, n=400, Zipf 1.1, 3 seeds)

| rule | λ | h_0 | h_5 | h_10 | c_10 |
|---|---|---|---|---|---|
| empirical | 0 | 0.00 | 0.00 | 0.00 | 0.15 |
| good_turing | 0 | 0.14 | 0.87 | 0.91 | 1.00 |
| good_turing | 0.3 | 0.14 | 0.58 | 0.73 | 1.00 |

- Dichotomy appears immediately.
- Good-Turing coverage stays at 1.0 because the uniform mass on U \ S_t covers every truth. That is a quirk of the rule, not a finding; flag it.
- m_t (monofact rate) rises with h_t under good_turing, consistent with the mechanism in the proposal.

### 2026-11-05, follow-ups (|L*|=2000, |H|=20000, ρ=0.1, Zipf 1.1, 5 seeds, 30 generations)

1. **drop_singletons, fixed** (N_1 now taken before the filter, so breadth stays on). Under good_turing, filtering lowers terminal h a lot but never gets it below 0.1. At λ=0, h goes from 0.91 to 0.49 (n=200) and from 0.91 to 0.15 (n=3200). At λ=0.5 it goes from 0.70 to 0.42 (n=200) and from 0.43 to 0.15 (n=3200). The gain shrinks as λ grows (about 0.02 to 0.05 at λ=0.9). With the filter on, h is no longer monotone in λ: λ=0.1 ends higher than λ=0. The earlier "h=0 under drop_singletons" was a bug, not a result.
2. **Seeded false facts** (init_false_frac ∈ {0.02, 0.05, 0.1}, n=800). Empirical, λ=0: h stays above 0 at t=30 in 12/15 runs (up to 0.14). The support shrinks to about 30 items and up to 3 of the top 20 are false. This is the third regime, collapse that keeps false facts. With λ=0.3, fresh data drives h to 0 in every run by t≈20. Good-Turing: false_mass_ge2 rises from 0 to a peak of about 0.11 at t=3 (λ=0), then settles near 0.03 to 0.04. So false facts do get repeated, but once h saturates most false mass is spread over singletons again.
3. **m_{t+1}/m_t** (good_turing, λ=0, no filter). While m < 0.3 the ratio is 1.4 to 1.5, larger than the predicted ≈1.33. It drops below 1.33 once m passes about 0.4 to 0.5, which is t=2 for n=200, t=3 for n=400 to 800, t=4 for n=1600 and t=5 for n=3200. After that m saturates near 1.

| n | t=0 | t=1 | t=2 | t=3 | t=4 | t=5 |
|---|---|---|---|---|---|---|
| 200 | 1.41±.07 | 1.34±.07 | 1.22±.10 | 1.04±.05 | 1.01±.02 | 1.00±.02 |
| 400 | 1.41±.11 | 1.39±.08 | 1.27±.06 | 1.17±.02 | 1.05±.02 | 1.00±.01 |
| 800 | 1.49±.07 | 1.37±.06 | 1.40±.04 | 1.24±.04 | 1.11±.04 | 1.03±.01 |
| 1600 | 1.42±.05 | 1.44±.04 | 1.39±.05 | 1.33±.03 | 1.19±.02 | 1.09±.03 |
| 3200 | 1.48±.05 | 1.43±.04 | 1.41±.03 | 1.35±.04 | 1.29±.03 | 1.17±.02 |

## Open questions to raise Thursday

1. Breadth must be defined relative to q_t, not p (Surbhi). Our rule already samples from q_t; the definition in shared/model.md needs to match. Confirm this is what she meant.
2. False facts do not stay singletons under good_turing. Measure: fraction of sample mass on false facts with count ≥ 2, per generation.
3. Three regimes, not two: can the empirical rule collapse onto a false fact if the initial sample contains one? Under our setup generation 0 is from p so it cannot; with λ<1 and a nonzero initial h it can. Worth one experiment.
4. What λ keeps h_t bounded? Phase diagram over (λ, n) from the default config.

## Figures to bring

- [ ] results/default/trajectories.png (h, c, m vs t, three rules, λ=0)
- [ ] results/default/phase_good_turing.png (terminal h over λ × n)
- [ ] same phase diagram with filter=drop_singletons for comparison

## Done / stale

- 2026-11-02: repo scaffolded, simulator baseline runs.
