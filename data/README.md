# Data

All files are numpy `.npz` archives unless noted. Everything here was collected from the full runs by the `make_*.py`
scripts in `full_runs/`.

**`vt_events/`**: background triggers and injections of each search, from which all sensitive volumes follow. The format is
described in `dotsearch/vt.py`. Names: `<region>_<signals>`; `nsbh_mc2.4` and `nsbh_mc4.0` are the two chirp-mass patches.

- searches: `dotsearch`; `full` (whole library at every sample); `cut_global` (energy cut, then whole library); `iashm`; `b22`
  ((2,2)-only bank); `upper_bound` (NSBH: VT bound without the energy cut)
- source parameters: `e10`, `e20` (eccentricity at 10 and 20 Hz), `chi1_perp` (in-plane spin of the black hole), `eff_b22`
- `bbh2_eccentric_precessing_12841pts*`: the smaller library of App. E, without the signal-consistency test, on the 100 noise
  segments with the full statistic and on all 400
- `b22` and `iashm` use only the templates of the region itself; `b22_ext` and `iashm_ext` (BBH) include the sub-banks of the
  neighbouring regions that overlap it (App. G)
- `bbh7_aligned`: aligned spins, q > 1/18; `q` is the mass ratio
- `bbh7_only22`: `dot-search` built only for quasi-circular (2,2) signals (Fig. 7c)
- `bbh2_two_detectors`: network triggers for energy cuts that pass a fraction `p` of the samples (names end in `_<p>`); `sum` is the sum of the single-detector statistics, `coherent` is Eq. (I1)

**`effectualness/`**: match of each test signal with the best template of each search (`eff_<search>`), and its weight.

**`inputs/`**: what the searches need to run.

- `detector.npz`: whitening filter (1 / amplitude spectral density, O4a) on the frequencies 15-512 Hz
- `bbh{2,4,7}_masses.npz`: component masses that cover each region, and draws from the astrophysical population
- `bbh7_aligned_masses.npz`: masses and aligned spins for `run_bbh7_aligned.py` (q > 1/18)
- `bbh{2,4,7}_ias_bank.npz`: the IAS template bank in each region and the neighbouring sub-banks that overlap it (see the main README)

**`results/`**: `bbh0_library.csv` (library of App. H 2), `energy_cut_settings.json` (App. D and Fig. 6c), `method_figure.npz`
(Fig. 6), `single_numbers.json` (three numbers quoted from runs that are not included).
