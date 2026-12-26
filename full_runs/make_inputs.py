"""Collect the inputs of the precessing BBH searches into data/inputs/ (already in the repository).

Needs the IAS pipeline and its O4 template bank, which are not public; kept to document where the inputs come from.
Usage: DOTSEARCH_RUNS=<directory of the full runs> python make_inputs.py
"""
import os, sys
from pathlib import Path
import numpy as np

RUNS = Path(os.environ['DOTSEARCH_RUNS']); sys.path.insert(0, str(RUNS / 'precessing' / 'scripts'))
import pfw                                                          # noqa: E402  (loads the IAS pipeline)
fw = pfw.fw
OUT = Path(__file__).resolve().parents[1] / 'data' / 'inputs'; OUT.mkdir(exist_ok=True)
BANKS = {2: ['2_0', '2_1', '2_2', '3_1', '3_2'], 4: ['3_1', '3_2', '4_1', '4_2', '5_1', '5_2'],
         7: ['6_0', '6_1', '6_2', '7_0', '7_1', '8_0', '8_1']}      # sub-banks that overlap each region

for ib, sub in BANKS.items():
    ref = fw.load_bank(ib, 0); i0, i1 = fw.band(ib)
    np.savez_compressed(OUT / 'detector.npz', i0=i0, whitening=ref.wt_filter_fd[i0:i1].real)
    pfw.POP = False; cover, _ = pfw.region_masses(ib, 'train')      # training set of the template bank
    pfw.POP = True; train, _ = pfw.region_masses(ib, 'train'); test, _ = pfw.region_masses(ib, 'test')
    np.savez_compressed(OUT / f'bbh{ib}_masses.npz', cover=cover[:, :2], population_train=train[:, :2], population_test=test[:, :2],
                        f_unwrap=ref.fs_unwrap, f_fit=ref.fs_basis, w_fit=ref.wts)
    out = {}
    for k, b in enumerate(sub):
        bank = fw.load_bank(*map(int, b.split('_'))); assert np.array_equal(bank.wt_filter_fd, ref.wt_filter_fd)
        old = f'{fw.PROJ}/cache/prodgrid_BBH_{b}.npy'; key = f'BBH_{b[0]}'
        grid = np.load(old) if os.path.exists(old) else bank.get_coeff_grid(delta_calpha=fw.TBP.delta_calpha[key], fudge=fw.TBP.fudge[key])
        c = grid[:, :bank.ndims]                                    # grid coordinates; the forests predict the other coefficients
        full = np.c_[c, bank.randomforest.predict(c)]; hm = bank.randomforest_HM.predict(c)
        r = bank.HM_amp_ratio_samples[0].astype(np.float64)
        out.update({f'{k}_{n}': v for n, v in dict(
            f=bank.fs_basis, weights=bank.wts, mean_phase=bank.avg_phase_evolution, basis=bank.basis[:full.shape[1]], coeffs=full,
            mean_phase_hm=bank.avg_phase_evolution_HM, basis_hm=bank.basis_HM, coeffs_hm=hm, amplitudes=bank.amp,
            log_prior=np.load(f'{pfw.PPROJ}/cache/prior_BBH_{b}.npz')['logpi_nf0'], ratios=r, ratio_scale=bank.HM_amp_ratio_PSD_factor).items()})
    np.savez_compressed(OUT / f'bbh{ib}_ias_bank.npz', names=sub, **out)
    print(ib, {f.name: f.stat().st_size // 1024 for f in OUT.glob('*')})
