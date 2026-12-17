# Linear Weight-Space Extrapolation Anticipates Grokking

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25342474.svg)](https://doi.org/10.5281/zenodo.25342474)

**Paper (preprint):** https://doi.org/10.5281/zenodo.25342474

Code, raw logs and paper source for *Linear Weight-Space Extrapolation Anticipates Grokking: Iterate Averaging Lags in Drift-Dominated Training Dynamics*.

**Idea in one line:** while a network waits to "grok", its weights move in a nearly straight line. Extrapolating that line forward (`w + H * v`) gives a checkpoint that generalizes hundreds of steps before the network does, while averaging the weights (EMA) only lags behind.

## Contents

| Path | What it is |
|---|---|
| `paper_preprint.pdf` | Paper with author name (for sharing / arXiv) |
| `paper_submission.pdf` | Anonymous version with line numbers (for double-blind review) |
| `tmlr/paper_tmlr_preprint.pdf` | Same paper in the TMLR template (the version on Zenodo) |
| `tmlr/paper_tmlr_submission.pdf` | Anonymous TMLR version |
| `paper.tex`, `refs.bib` | LaTeX source (ICLR 2027 template) |
| `code/common.py` | Modular-arithmetic data (p = 97) and models (embedding MLP, 1-layer Transformer) |
| `code/run2.py` | Training with signed-horizon probes, extrapolation jumps, Grokfast, relative horizons |
| `code/jobs_*.txt` | Exact command line of all 153 runs |
| `code/make_figs.py`, `make_fig4.py`, `make_fig5.py`, `fill_main.py` | Figures and the main results table |
| `results/` | One JSON log per run (metrics every 50 steps; 100 for Transformers) |
| `figs/` | Figures as used in the paper |

## Reproduce

Runs on CPU; no GPU needed. All 153 runs take roughly eight hours on 4 cores.

```bash
pip install -r requirements.txt
cd code
cat jobs_main.txt jobs_more.txt jobs_rel.txt | xargs -P 4 -I{} sh -c '{}'
python3 make_figs.py && python3 make_fig4.py && python3 make_fig5.py
```

A single run, e.g. modular addition with 45% training data:

```bash
python3 run2.py --op add --frac 0.45 --seed 0 --out ../results/example.json
```

## Build the paper

```bash
pdflatex paper_preprint && bibtex paper_preprint && pdflatex paper_preprint && pdflatex paper_preprint
```

## Citation

```bibtex
@misc{kporvi2026extrapolation,
  title     = {Linear Weight-Space Extrapolation Anticipates Grokking: Iterate Averaging Lags in Drift-Dominated Training Dynamics},
  author    = {Kporvi, Sedem},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25342474},
  url       = {https://doi.org/10.5281/zenodo.25342474}
}
```
