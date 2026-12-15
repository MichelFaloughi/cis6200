# Final report

`report.tex` (ICLR 2027 template, unchanged style files) is the final report. Upload this folder to Overleaf, or build locally:

```bash
cd report && pdflatex report && bibtex report && pdflatex report && pdflatex report
```

The four `fig_*.pdf` figures are drawn by `python report/make_figures.py`
(data: `lm/summary/gpt_v2_all.csv`, committed, and `results/{sweep,accumulate,w3match}`, the same as the poster).
`results/` is not committed; regenerate it with the sim configs, about 90 s:
`for c in sweep accumulate w3match; do python sim/run.py --config sim/configs/$c.yaml; done`.
The PNG figures come from `lm/figures/` (bigram and single-generation GPT runs).
