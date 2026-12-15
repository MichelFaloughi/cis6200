# W1: theory (Mohit)

The theory is written up in the final report, `report/report.tex`: the Theory section (one-step lower bound on the next generation's hallucination for a Good-Turing learner, growth of the monofact rate without fresh data, and the extension of the Kalai-Vempala bound to false training data) and the Proofs appendix.

The simulator checks these results numerically: `python sim/checks.py` (exact identities) and `python sim/poster.py theory` (bounds vs simulated steps).
