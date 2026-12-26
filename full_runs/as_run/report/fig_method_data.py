"""Data for the method summary figure (fig_method.py) -> report/fig_method_data.npz. Read-only on all inputs.
(a) SVD basis spectra: normalized squared singular values of the training-signal matrix (cached bases).
(b) Per-point rank: residual power of the 42 inertial-frame mode vectors of a library point vs rank r,
    BBH-2 precessing pool vs its aligned-spin twin pool (same draws, in-plane spins zeroed).
(c) Stage-1 cut (BBH-2 precessing, population): 16-subspace cut statistic on noise samples and on detected injections.
(d) Local marginalization: deficit of the local statistic (m nearest points to theta_star) vs the full library sum,
    for detected injections at their peak sample.
Usage: IB=2 POP=1 python fig_method_data.py"""
import os, sys, glob
import numpy as np
from scipy.special import logsumexp
sys.path.insert(0, '@RUNS@/precessing/scripts')
os.environ.setdefault('IB', '2'); os.environ.setdefault('POP', '1')
import pfw, pmsl
PP = '@RUNS@'
out = {}

# (a)
BAS = {'BBH2_P': f'{PP}/precessing/cache/basis_BBH_2_P_n8000_s12_k800.npz',
       'BBH4_P': f'{PP}/precessing/cache/basis_BBH_4_P_n8000_s12_k800.npz',
       'BBH7_P': f'{PP}/precessing/cache/basis_BBH_7_P_n8000_s12_k800.npz',
       'BBH2_E': f'{PP}/ecc/cache/basis_BBH_2_E_e0.4_f10_n8000_s12_k400.npz'}
for k, f in BAS.items():
    lam = np.load(f)['lam'].astype(np.float64); out[f'lam_{k}'] = lam[:400] / lam.sum()
print('a done', flush=True)

# (b)
NPT = 1000
for tag, ps in [('P', 'n24000_K100_no48'), ('Z', 'n12000_K100_no48')]:
    z = np.load(f'{PP}/precessing/cache/pool_BBH_2_{tag}_{ps}.npz')
    M = pmsl.modes_from_pool(z['C'][:NPT], z['iota'], z['phi'])
    s2 = np.stack([np.linalg.svd(m, compute_uv=False) ** 2 for m in M])
    out[f'resid_{tag}'] = 1 - np.cumsum(s2, 1)[:, :20] / s2.sum(1, keepdims=True)
    del z, M
print('b done', flush=True)

# (c), (d)
R = f'{PP}/precessing/results/p3_BBH2_P_pop'
S = [np.load(f'{R}/noise_seg{i}.npz') for i in range(96)]
nsub = np.concatenate([s['sub'] for s in S]).astype(np.float64)
nmlr = [s['mlr'].astype(np.float64) for s in S]
T = 96 * 262144 / 2048
bb = np.sort(np.concatenate([a.reshape(-1, 256).max(1) for a in nmlr]))[::-1]
thr_full = bb[int(1e-3 * T)]                                  # full statistic at FAR 1e-3 / s
thr_cut = float(np.quantile(nsub, 1 - 1e-3))
qs = np.logspace(np.log10(np.quantile(nsub, 0.5)), np.log10(nsub.max()), 200)
out['noise_ccdf_x'] = qs; out['noise_ccdf'] = np.array([(nsub > q).mean() for q in qs])
out['thr_cut'] = thr_cut; out['thr_full'] = thr_full
del nsub, S

z = np.load(f'{pfw.PPROJ}/cache/pool_BBH_2_P_n24000_K100_no48.npz')
lib = np.load(f'{pfw.PPROJ}/results/p2y_BBH2_lib_P_n24000_K100_no48_K100_r8_theta0.95.npy')
Q, _, _ = pmsl.compress(pmsl.modes_from_pool(z['C'][lib][:, :, :100], z['iota'], z['phi']), 8)
del z
u = Q[:, 0]
MS = np.array([1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, len(lib)])
sub_s, w_s, dl, mlr_s = [], [], [], []
for f in sorted(glob.glob(f'{R}/inj_*.npz')):
    I = np.load(f)
    w = I['sigma'] ** 3 * I['wimp']; t = I['mlr'].argmax(1); n = len(w); a = np.arange(n)
    det = I['mlr'][a, t] > thr_full
    sub_s.append(I['sub'].max(1)[det]); w_s.append(w[det]); mlr_s.append(I['mlr'][a, t][det])
    L = I['L']
    for i in np.nonzero(det)[0]:
        Li = L[i, t[i]].astype(np.float64); j1 = int(I['j1'][i, t[i]])
        nb = np.argsort(-np.abs(u[j1].conj() @ u.T))
        full = 2 * logsumexp(Li)
        dl.append([full - 2 * logsumexp(Li[nb[:m]]) for m in MS])
    print(f, int(det.sum()), flush=True)
out['inj_sub'] = np.concatenate(sub_s); out['inj_w'] = np.concatenate(w_s); out['inj_mlr'] = np.concatenate(mlr_s)
out['dl'] = np.array(dl); out['ms'] = MS
np.savez(f'{PP}/report/fig_method_data.npz', **out)
print('saved', {k: np.shape(v) for k, v in out.items()}, flush=True)
