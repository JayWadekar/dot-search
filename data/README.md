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
- `bbh2_two_detectors`: network triggers; `sum` is the sum of the single-detector statistics, `coherent` is Eq. (H1)

**`effectualness/`**: match of each test signal with the best template of each search (`eff_<search>`), and its weight.

**`inputs/`**: what the searches need to run.

- `detector.npz`: whitening filter (1 / amplitude spectral density, O4a) on the frequencies 15-512 Hz
- `bbh{2,4,7}_masses.npz`: component masses that cover each region, and draws from the astrophysical population
- `bbh{2,4,7}_ias_bank.npz`: the part of the IAS template bank in each region (see the main README)

**`results/`**: `bbh0_library.csv` (library of App. G 2), `energy_cut_settings.json` (App. D and Fig. 6c), `method_figure.npz`
(Fig. 6), `single_numbers.json` (three numbers quoted from runs that are not included).
