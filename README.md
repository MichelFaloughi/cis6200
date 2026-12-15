# Inherited Hallucinations: Breadth versus Collapse under Recursive Training

CIS 6200 (Emerging Theory of LLMs) group project.
Mohit Shah, Michel Faloughi, Madhav Sharma.

## Question

When generation t+1 is trained on samples from generation t, does hallucination mass h_t grow, shrink, or stabilize, and which property of the generator decides it? Our hypothesis: breadth (the property that forces hallucination in one generation, Kalai & Vempala 2024) is the switch between compounding falsehood and silent collapse. Fresh real data (fraction λ) interpolates.

## Layout

```
report/    final report (LaTeX, ICLR template) and its figures; see report/README.md
theory/    W1 (Mohit): the theory is written up in the report (Theory section and Proofs appendix)
sim/       W2 (Michel): NumPy simulator, parameter sweeps, phase diagrams
lm/        W3 (Madhav): templated factoid corpus, bigram and small-GPT retraining loops
           (results, figures and findings: lm/README.md)
poster/    poster (poster.pdf) and the script that draws its figures
shared/    single source of truth for the model definition and metrics
```

`shared/model.md` is the only file every workstream depends on. Change it there, not in code comments.

## Quick start (sim)

```bash
pip install -r sim/requirements.txt
python sim/checks.py                                   # simulator vs exact identities in the theory notes
for c in sweep seeded accumulate w3match horizon zipf; do python sim/run.py --config sim/configs/$c.yaml; done   # ~90 s
python sim/poster.py                                   # poster figures -> sim/figures/
python sim/plots.py results/sweep                      # exploratory figures
```

Poster figures: `sim/figures/poster_sim_*.png`. Results CSVs go to `results/` (not committed; rerun the configs).

## Status

- [x] Model definition revised per proposal feedback (breadth w.r.t. q_t, mixed true/false sample, no singleton assumption)
- [x] W1 theory: one-step lower bound on h_{t+1}, monofact growth, Kalai-Vempala extension to false training data (report, Theory section)
- [x] W2 simulator: trajectories of (h_t, c_t, m_t) per rule
- [x] W2 phase diagram over (λ, n), four regimes; interventions (drop singletons, fact-checker, accumulate); W3-matched runs; checks against W1 bounds
- [x] W3 bigram loop
- [x] W3 GPT loop (3 generations, midterm)
- [x] W3 phase 2: 12-generation GPT loops, accumulate vs replace (with fixed-compute control), interventions (λ, drop singletons, fact-checker), Zipf and paraphrase variants. Poster figures: `lm/figures/poster_compounding.png`, `lm/figures/poster_fixes.png`; all runs in `lm/summary/gpt_v2_all.csv`
- [x] Poster (`poster/poster.pdf`)
- [x] Final report (`report/`)

## References

See the Related Work section and bibliography of the report (`report/report.bib`).
