# Final report

`report.tex` (ICLR 2027 template, unchanged style files) is the final report. Upload this folder to Overleaf, or build locally:

```bash
cd report && pdflatex report && bibtex report && pdflatex report && pdflatex report
```

The four `fig_*.pdf` figures are drawn from the committed results by `python report/make_figures.py`
(data: `lm/summary/gpt_v2_all.csv` and `results/{sweep,accumulate,w3match}`, the same as the poster).
The PNG figures come from `lm/figures/` (bigram and single-generation GPT runs).
