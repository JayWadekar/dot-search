# Guide for coding agents

`dot-search` is a matched-filter search for precessing, eccentric and higher-harmonic gravitational waves. This repository holds
a clean implementation for precessing binary black holes (`dotsearch/`), and the data and scripts behind the paper. Read
`README.md` for the overview and for which script makes which figure. This file has what you need to use or change the code.

## Setup and checks

Run everything from the repository root. There is no package to install: scripts elsewhere need
`PYTHONPATH=/path/to/dot-search` (the code reads `data/` by its position in the repository).

```bash
conda env create -f environment.yml && conda activate dot-search
python tests/test_quick.py       # conventions, statistic, template banks against stored results; 2 min on 8 cores
python check_numbers.py          # 210 numbers of the paper from data/; 10 s; must end with "0 differ"
python figures/make_all.py       # all figures; 1 min; overwrites figures/output/
```

- Changed `dotsearch/`: run `tests/test_quick.py`. Changed `cost.py`, `vt.py`, `effectualness.py` or `data/`: also `check_numbers.py`.
- A change that should improve sensitivity needs injections and noise: start with `notebooks/02_small_search.ipynb` (16 min on 8
  cores), then `full_runs/run_bbh_precessing.py 7` (about 1.3 h on 36 cores). Quote the bootstrap error of `vt.vt_ratio`; with few injections
  it is larger than most effects.
- Set `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS` and `NUMBA_NUM_THREADS` before importing numpy; otherwise the code uses all cores.
- Waveforms are generated in forked processes (`n_cores`), so the code needs Linux or macOS.

## Data flow

```
masses, spins --waveforms--> training signals S --library.svd_basis--> basis B
candidates    --library.mode_coefficients--> M --compress--> Q, W --place--> library points --population_weights--> weights
data d --simulate.matched_filter(d, B)--> Z --DotSearch.energy--> samples above the cut --DotSearch.local--> statistic
statistic of noise and injections --search.collect_events--> event file --vt.vt_ratio--> VT ratio at fixed false-alarm rate
```

`search.build_library` and `search.Comparison` run these steps with the settings of the paper.

## Arrays and conventions

| Name | Shape | Meaning |
|---|---|---|
| `theta` | (n, 8) | m1, m2, s1x, s1y, s1z, s2x, s2y, s2z; detector-frame solar masses, spins at 15 Hz |
| `epsilon` | (n, 4) | iota, phi_ref, F_plus, F_cross |
| `S` | (n, n_freq) | whitened signals, unit norm, on `waveforms.FREQS` (15-512 Hz) |
| `d` | (n_freq,) | whitened data on the same frequencies |
| `B` | (N_SVD, n_freq) | basis, orthonormal rows; a signal is `s ~= c @ B` with `c = s @ B.conj().T` |
| `M` | (n, 42, N_SVD) | mode vectors; `kappa(epsilon) @ M` gives `c`, up to normalization |
| `Q`, `W` | (J, r, N_SVD), (J, 42, r) | `M ~= W @ Q` (Eq. 3); rows of `Q` orthonormal, largest power first |
| `weights` | (J,) | prior of the library points, sums to 1 |
| `Z` | (time, N_SVD) | filter outputs z_k(t) = <b_k\|d>(t) = sum_f conj(b_k) d exp(2 pi i f t) |

- `matched_filter` returns (filters, time) and `matched_filter_near` returns (time, filters). `DotSearch` takes (time, N_SVD).
- The template is conjugated, never the data. The complex SNR of a unit-norm template with coefficients `c` is `Z @ c.conj()`.
- Noise has <|z_k|^2> = 2, so |rho|^2 follows a chi^2 distribution with two degrees of freedom.
- `DotSearch` returns 2 ln(likelihood ratio), on the scale of rho^2, not rho. Samples below the energy cut get `-inf`.
- Statistics of different searches are not comparable by value. Compare them only at the same false-alarm rate (`vt.py`).
- A segment is 128 s at 2048 Hz (2^18 samples). A background trigger is the largest statistic in 256 samples.
- Signals are aligned in time (`waveforms.arrival_time`) before the SVD. Without this the basis needs many more vectors.
- Random seeds are fixed, and the order of the draws matters: changing a number of draws changes all later ones. Injection `i`
  is the same as in the stored event files only if seeds and draw counts are kept.
- Compute costs are modelled (`cost.py`, microseconds per output sample on one core), not timed.

## Minimal example

A small BBH-7 library, and its statistic around one injection (about 1 min on 8 cores):

```python
from dotsearch import search, simulate as sim, statistic as st
from dotsearch.region import Region

region = Region(7)                                         # 2, 4 or 7
lib = search.build_library(region, n_training=400, n_candidates=150, n_orientations=24, n_population=400)
ds = st.DotSearch(lib['Q'], lib['W'], lib['weights'], subspaces=lib.get('subspaces'))
theta, S, sigma = search.test_signals(region, 1)
d = sim.Injections(S, sigma).data(0)                       # signal in noise
Z = sim.matched_filter(d, lib['B']).T                      # (2^18, N_SVD); the signal arrives near sample 0; time wraps around
x = ds(Z, energy_threshold=30.0)                           # 2 ln(likelihood ratio) at every sample
print(x.max(), x.argmax())
```

Keep the default sizes of `build_library` for results: this library is too small to be sensitive.

## Where to change what

| Task | Where |
|---|---|
| another mass range | `region.py` (`SETTINGS`), and a file like `data/inputs/bbh7_masses.npz`: mass samples and the inputs of `waveforms.arrival_time` |
| another detector or noise curve | `data/inputs/detector.npz`: `whitening` = 1 / ASD on the band, `i0` = index of its first frequency. The template-bank files assume the present curve |
| another waveform model | `waveforms.polarizations`; `mode_vectors` works for any model made of the modes in `MODES` |
| energy cut, theta_star, marginalization | `statistic.DotSearch`: `energy`, `find_theta_star`, `marginalize` |
| size and accuracy of the library | `library.place` (`match`), `region.SETTINGS` (`n_svd`, `r`, `n_candidates`) |
| compute of a changed method | `cost.py`; keep it consistent with the operations in `statistic.py` |

After changing the basis, library or energy cut, compute the energy threshold again (`Comparison.set_energy_threshold`).
`TemplateBank` exists only for regions 2, 4 and 7, and uses the templates of the region itself unless `neighbours=True` (searches
`b22_ext` and `iashm_ext` in `data/`); `DotSearch` does not need it.

## Limits

- Aligned spins: `full_runs/run_bbh7_aligned.py` runs `dotsearch/` on aligned-spin signals, compared with IAS-HM.
- Not in `dotsearch/`: eccentric, NSBH and two-detector searches. Their original scripts are in `full_runs/as_run/`; they need
  software and template banks that are not public. Do not try to run them, and do not take them as a model for new code.
- Simulated Gaussian noise only: there is no reading of detector data, no glitch rejection beyond the power chi^2 test, and no
  significance over a network.
- `data/` holds outputs of long runs. Do not edit it by hand, and do not change printed paper values in `check_numbers.py` to make
  a check pass.

## Style

Short numpy functions that work on whole arrays. Docstrings give the shapes and the equation or section of the paper. Symbols
follow the paper (`Q`, `W`, `kappa`, `r`).
