# dot-search

Code, data and figures for the paper

> **One `dot-search` to find them all: a fast, unified method for precessing, eccentric and higher-harmonic gravitational
> waves**, D. Wadekar et al. (in preparation)

`dot-search` is a matched-filter search for compact binaries that includes spin precession, orbital eccentricity and higher
harmonics, and costs less than a traditional search that uses only the quasi-circular (2,2) mode. It factorizes the signal
twice:

1. **Orientation from physics.** A signal is a sum of modes, which depend on the masses, spins and eccentricity, times
   coefficients that depend only on the source orientation (Eq. 2 of the paper).
2. **A small basis.** The modes of all binaries in a region of parameter space are combinations of ~100 SVD vectors (Eq. 3).

We filter the data only with the SVD vectors. The signal-to-noise ratio of any binary at any orientation is then a dot
product of short vectors (Eq. 4). At the few times where the filter outputs have enough energy, we marginalize over the
orientation and over nearby binaries (Eqs. 5-7).

![Sensitivity against compute](figures/output/fig02_bbh.png)

**IAS search pipeline.** For the comparison with template-bank searches, `dotsearch/template_bank.py` adapts a few functions of
the IAS search pipeline, and `data/inputs/bbh*_ias_bank.npz` is part of its O4 template bank; both are included with the
agreement of their authors. If you use them, please cite [arXiv:2310.15233](https://arxiv.org/abs/2310.15233) and
[arXiv:2405.17400](https://arxiv.org/abs/2405.17400).

## Install

```bash
git clone https://github.com/JayWadekar/dot-search.git
cd dot-search
conda env create -f environment.yml        # 5-30 minutes, depending on the connection
conda activate dot-search
```

The figures use LaTeX fonts if `latex`, `dvipng` and `gs` are installed, and matplotlib's fonts otherwise. The three
schematics (Figs. 1, 4 and 5) need `pdflatex` with TikZ.

## Start here

| | What | Time |
|---|---|---|
| `python figures/make_all.py` | all figures, written to `figures/output/` | 1 min |
| `python check_numbers.py` | recomputes 210 numbers quoted in the paper and compares them with the printed values | 10 s |
| `python tests/test_quick.py` | checks the installation and the method against stored results of the paper | 2 min on 8 cores |
| [`notebooks/01_method_walkthrough.ipynb`](notebooks/01_method_walkthrough.ipynb) | the method step by step, for one binary | 1 min |
| [`notebooks/02_small_search.ipynb`](notebooks/02_small_search.ipynb) | a complete small search from scratch: library, noise, injections, comparison with two template banks | 16 min on 8 cores |
| [`notebooks/03_results.ipynb`](notebooks/03_results.ipynb) | how the sensitive volumes follow from the stored triggers | 10 s |

**Coding agents:** [`AGENTS.md`](AGENTS.md) has the array conventions, a minimal example, where to change what, and how to check
a change. It is also a compact reference for people who want to use the code.

## Figures

Every figure is made in seconds from small processed files. "Full run" is what it takes to regenerate those files.

| Figure | Script (in `figures/`) | Data (in `data/`) | Time | Full run |
|---|---|---|---|---|
| 1. Summary of the method | `fig01_summary.tex` | `figures/fig01_data/` | 2 s | `full_runs/as_run/report/` |
| 2. BBH: sensitivity and compute | `bbh.py` | `vt_events/bbh2_*`, `effectualness/bbh2_*` | 10 s, with 7 | (b): `run_bbh_precessing.py 2`; (a), (c): `as_run/` |
| 3. NSBH: sensitivity and compute | `nsbh.py` | `vt_events/nsbh_*`, `effectualness/nsbh_*` | 4 s | `as_run/` |
| 4. Matrix operations | `fig04_matrix_operations.tex` | none (schematic) | 2 s | |
| 5. Optimization loop | `fig05_optimization_loop.tex` | none (schematic) | 2 s | |
| 6. Approximations of the statistic | `method.py` | `results/method_figure.npz`, `results/energy_cut_settings.json` | 20 s | `as_run/` |
| 7. Precessing, BBH-7 | `bbh.py` | `vt_events/bbh7_precessing`, `effectualness/bbh7_precessing` | with 2 | `run_bbh_precessing.py 7` |
| 8. Aligned spins, BBH-7 | `bbh.py` | `vt_events/bbh7_aligned`, `effectualness/bbh7_aligned` | with 2 | `run_bbh7_aligned.py` |
| 9. Two detectors | `two_detectors.py` | `vt_events/bbh2_two_detectors` | 8 s | `as_run/` |
| Table I | `check_numbers.py` | `vt_events/*` | 10 s | precessing BBH: `run_bbh_precessing.py 2`, `4`, `7`; others: `as_run/` |
| Tables II and III | `check_numbers.py`, `dotsearch/cost.py` | `results/bbh0_library.csv` | 10 s | |

The full runs, their settings and run times are described in [`full_runs/README.md`](full_runs/README.md).

## Layout

```
dotsearch/            the method; each file starts with the section of the paper that it implements
  waveforms.py          precessing signals, their 42 mode vectors and orientation coefficients     Sec. II A, Eq. 2, App. B
  library.py            SVD basis, truncation to rank r, greedy placement, prior weights           Sec. II B, Eq. 3
  statistic.py          energy cut, search for theta_star, marginalization                         Secs. II C, III, Eqs. 4-6
  cost.py               compute model                                                              Eq. 7, App. H
  template_bank.py      the (2,2)-only and IAS-HM searches that we compare with                    Sec. IV A
  simulate.py           noise, injections, matched filter, signal-consistency test                 Sec. IV A, App. E
  search.py             the complete comparison for one region
  vt.py, effectualness.py   sensitive volume at fixed false-alarm rate; weighted quantiles         App. E
  region.py             settings of the three BBH regions                                          Table III
data/                 inputs of the searches and small processed results (11 MB); see data/README.md
figures/              one script per figure, and the figures
notebooks/            start here to learn the method
tests/                fast checks to run after changing the code
full_runs/            scripts for the full comparisons, and the collection of data/ from their outputs
```

`dotsearch/` covers precessing BBH signals. The eccentric, NSBH and two-detector searches use the same equations with the
changes of Sec. II D and App. C, E and H; their original scripts are in `full_runs/as_run/`.

## What the results are, and are not

- Simulated stationary Gaussian noise at the O4a sensitivity; no real data.
- Compute is modelled from the measured time of each operation (`cost.py`), not measured end to end.
- "IAS-HM" is our reimplementation of the ranking statistic of that search for a single detector, not the full pipeline.

## License

[MIT](LICENSE). If you use this code, please cite the paper.
