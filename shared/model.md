# Model definition (single source of truth)

Status: **revised 2026-11-30** after proposal feedback, using Mohit's theory notes (TheoryNotesCIS6200.pdf, shared Drive, P0 to P5) and the W2/W3 results. Section and theorem numbers below refer to those notes.

## Setting

- Finite universe U of factoids.
- Truth set L* ⊆ U, hallucination set H = U \ L*, with |L*| ≤ ρ|H|.
- Long-tailed source p on L* (Zipf with exponent s).
- Generation 0 trains on n i.i.d. draws from p. Option init_false_frac (default 0): that fraction of the generation-0 sample is replaced by draws uniform on H. Fresh data in later generations is always from p.
- Generation t+1 trains on n draws; each is fresh from p with probability λ ∈ [0,1], otherwise drawn from q_t. So the draws are i.i.d. from r_t = (1 − λ)q_t + λp (Convention A in the notes).
- Mode (default replace): replace trains generation t on its own n draws; accumulate trains it on all draws from generations 0..t (pooled size n(t+1)).
- Optional filter F applied to the sample before training:
  - **drop_singletons**: remove every item with count 1.
  - **fact_check**: an oracle removes each false draw independently with probability `catch` (default 0.5). Replace mode only.
- Which sample N_1 comes from (option gt_n1, only matters for good_turing with a filter):
  - **filtered** (theory's filter F, P5): the generator is fit to what is left after F, so drop_singletons forces the reserve to 0. This matches a real model trained on filtered data, and the poster uses it.
  - **raw** (default in code, the Nov 5 convention): N_1 and m_t = N_1 / n come from the sample before F, so good_turing keeps its reserve after filtering. Kept as an ablation.

## Generator rules

Given a (filtered) sample X_t with empirical distribution p̂_t, support S_t, and singleton count N_1:

- **empirical**: q_t = p̂_t. No breadth.
- **good_turing**: m_t = N_1 / n. q_t puts mass m_t uniformly on U \ S_t and mass (1 − m_t) on p̂_t.
- **add_alpha**: q_t ∝ counts + α on all of U.

## Breadth

From Mohit's notes (P0, Definition 3): breadth is measured against the source that actually produced the sample, r_t, not the original p. With m_{t+1} = N_1(X_{t+1})/n and true missing mass M_{t+1} = r_t(U \ S_{t+1}), the generator has breadth if m_{t+1} = M_{t+1}. Good-Turing is breadth to within 1/n in expectation (Lemma 3). The breadth of any generator g is b(g) = g(U \ S), its mass outside the sample (P5).

## Tracked quantities (per generation, all exact; the simulator knows L*)

- h_t = q_t(H): hallucination mass.
- c_t = |S_t ∩ L*| / |L*|: coverage, the share of true facts still in the (filtered) training data. Under good_turing this replaces the old support-based coverage, which was always 1 because the reserve covers every unseen fact. The old definition is kept as c_supp = |supp(q_t) ∩ L*| / |L*|.
- m_t = N_1 / n: monofact rate (missing-mass estimate), on the raw sample. mH: false singletons / n.
- phi: false fraction of the raw sample. f_unseen: |H \ S_t| / |U \ S_t|, the false share of the unseen set.
- false_mass_ge2: share of the raw sample on false facts with count ≥ 2. false_repeated_frac = false_mass_ge2 / phi (same as W3's metric).
- false_top_k: share of the k most likely items of q_t that are false (k = 20 in the sweeps, 100 in w3match to match W3).
- entropy, eff_support = exp(entropy) of q_t; eff_support_sample = exp(entropy) of p̂_t (effective number of distinct training facts).
- miscalibration: TV(q_t restricted to bins, true bin mass) per Miao & Kearns. Not implemented in sim/.

## Regimes (phase diagram labels)

Seed means at t = 0 and at the last generation T:

1. **Collapse**, if eff_support_sample(T) < 0.5 · eff_support_sample(0). It is **collapse onto false facts** if h_T ≥ 0.01, else **silent collapse**.
2. Otherwise **hallucinating** if h_T ≥ 0.1.
3. Otherwise **stable**.

The thresholds are choices, not derived. Collapse is measured on the training sample, not on q_t, because under good_turing the uniform reserve keeps eff_support of q_t large even when the data has collapsed.

## Known gaps (from feedback)

1. The Kalai-Vempala bound assumes the training sample lies in L*. Once hallucinations enter the sample it is mixed. Addressed in the notes (P4, under a random-world assumption).
2. An inherited false fact need not stay a singleton. Measured: false_repeated_frac is about 0.04 in the simulator (w3match, t = 11; good_turing spreads new falsehood uniformly) but about 0.4 to 0.9 in the W3 GPT runs (lm/summary/gpt_v2_table.md). The notes replace the heuristic m_{t+1} ≳ e^{-1} h_t with E[m_{t+1}] ≥ m_t G(m_t), G ≈ 1.37 (Theorem 1).
3. Mode collapse and rising h_t can coexist. The phase diagram labels four regimes (above).
