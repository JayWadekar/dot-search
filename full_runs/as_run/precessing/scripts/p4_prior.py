"""P4: per-template astrophysical prior for production aligned-HM search grids (read-only use of the repo).
For each sub-bank: train the template-prior flow with the repo's train_template_prior_flow on the population
calpha samples, with the INCLINATION-SAMPLED observable-volume weights Rij[0][:, 2] (the stored bank flows use the
edge-on Rij[1]), and cum_prior = p_banks (summed sensitive volume). Also a direct histogram on the search grid.
Saves cache/prior_BBH_{ib}_{isb}.npz with, per search template (same order as prod_filters):
  logd_nf0   : log density of the new flow (production-like: score + 2 logd)
  logpi_nf0  : log prior MASS per template (density renormalized so sum over the search grid = p_bank)
  logpi_hist : log mass from nearest-template assignment of the weighted samples (sum = p_bank, floored)
  logd_stored: log density of the stored bank flow (reference)
Usage: python p4_prior.py 3_1,3_2,4_1,...   (nothing is written outside this project)"""
import os, sys
import numpy as np
import h5py
import pfw
fw = pfw.fw
sys.path.insert(0, fw.REPO)
from hm_search import astrophysical_prior_HM as ap   # noqa: E402

TP = '@IAS_BANKS@/Template_prior'
info = np.load(f'{TP}/samples_info_1.0e+06.npz', allow_pickle=True)
hc = h5py.File(f'{TP}/calpha_samples_1.0e+06.hdf5', 'r')
hr = h5py.File(f'{TP}/Rij_mode_amp_ratios_1.0e+06.hdf5', 'r')
for b in sys.argv[1].split(','):
    ib, isb = (int(x) for x in b.split('_'))
    out = f'{pfw.PPROJ}/cache/prior_BBH_{ib}_{isb}.npz'
    if os.path.exists(out):
        print(b, 'exists'); continue
    bank = fw.load_bank(ib, isb); nd = bank.ndims; key = f'BBH_{ib}'
    old = f'{fw.PROJ}/cache/prodgrid_BBH_{ib}_{isb}.npy'
    grid = np.load(old) if os.path.exists(old) else bank.get_coeff_grid(
        delta_calpha=fw.TBP.delta_calpha[key], fudge=fw.TBP.fudge[key])
    grid = np.asarray(grid)[..., :nd]
    from prod_filters import prod_filters
    assert len(prod_filters(ib, isb)) == len(grid), 'grid/filter mismatch'
    cal = hc[f'BBH_{ib}_{isb}'][:][:, :nd]; rij = hr[f'BBH_{ib}_{isb}'][:]
    n = min(len(cal), rij.shape[1]); cal = cal[:n]; w0 = rij[0][:n, 2]
    pb = float(info['p_banks'][ib][isb])
    dc = fw.TBP.delta_calpha[key]
    model, _ = ap.train_template_prior_flow(bank, cal, w0, dc, pb, seed=0, progress_every=0)
    logd = model.log_prior(grid)
    m = logd - np.log(np.sum(np.exp(logd - logd.max()))) - logd.max() + np.log(pb)
    # histogram: nearest search template in calpha (grid spacing-scaled distance)
    sc = np.array([np.ptp(grid[:, k]) / max(len(np.unique(np.round(grid[:, k], 8))) - 1, 1) for k in range(nd)])
    from scipy.spatial import cKDTree
    _, nn = cKDTree(grid / sc).query(cal / sc)
    hist = np.bincount(nn, weights=w0, minlength=len(grid)); hist = np.maximum(hist, 1e-3 * hist[hist > 0].min())
    lh = np.log(hist / hist.sum() * pb)
    ls = bank.Template_Prior_NF.log_prior(grid) if bank.Template_Prior_NF is not None else np.zeros(len(grid))
    np.savez(out, logd_nf0=logd, logpi_nf0=m, logpi_hist=lh, logd_stored=ls, p_bank=pb, n_samp=n)
    print(b, 'templates', len(grid), 'samples', n, 'p_bank', pb, 'corr(nf0, hist) mass', np.corrcoef(m, lh)[0, 1].round(3),
          'corr(nf0, stored) dens', np.corrcoef(logd, ls)[0, 1].round(3), flush=True)
