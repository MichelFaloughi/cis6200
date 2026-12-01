# Poster (36 x 24 in, landscape)

Draft for the Dec 3 poster session (PDF due Wed Dec 2, 8 AM).

| File | What |
|---|---|
| `poster.pdf` | the poster, one page, 36 x 24 in |
| `poster.html` | source; edit text here and re-print |
| `make_figures.py` | all 8 figures, drawn at printed size in one style |
| `figures/` | `f_*.svg` (used by the poster) and `f_*.png` (previews) |

Rebuild:

```bash
for c in sweep accumulate w3match; do python sim/run.py --config sim/configs/$c.yaml; done   # simulator CSVs -> results/ (~1 min)
python poster/make_figures.py
"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" --headless=new --no-pdf-header-footer \
  --virtual-time-budget=3000 --print-to-pdf=poster/poster.pdf "file://$PWD/poster/poster.html"
```

Data sources: `lm/summary/gpt_v2_all.csv` (tiny GPT, W3) and `results/{sweep,accumulate,w3match}` (simulator, W2).
The theory bound, P3 closure and regime rule are imported from `sim/poster.py`, so the poster uses the same
definitions as Michel's figures and Mohit's notes (TheoryNotesCIS6200.pdf).

Layout, read left to right: (1-3) question, checkable world, mechanism; (4-6) it compounds, theory check, regimes;
(7) fixes; (8-9) what a real network adds, takeaways.
