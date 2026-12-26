"""F1: coefficients from the repo's equal-SNR amplitude grid (tbb.equal_snr_frequency_grid, f_amp) vs QR-pivot nodes. Same XPHM signals, sampled.
quad = weighted sum of conj(B) h over the grid; lsq = pseudo-inverse fit of NB basis vectors at the same frequencies. python f1_grid.py IB K NB"""
import sys, os
os.environ['OMP_NUM_THREADS'] = os.environ['OPENBLAS_NUM_THREADS'] = '6'
P = '@RUNS@'; sys.path.insert(0, f'{P}/precessing/scripts')
import numpy as np, scipy.linalg as sl, pfw
from threadpoolctl import threadpool_limits
ib, K, NB = map(int, sys.argv[1:4]); pfw.init_worker(ib); threadpool_limits(6); f = pfw._G['f']; df = f[1] - f[0]
B = np.load(f'{P}/precessing/cache/basis_BBH_{ib}_P_n8000_s12_k800.npz')['B'][:NB].astype(complex)
rows, _ = pfw.draw_params(ib, 'test', 10, 987, True); rng = np.random.default_rng(1)
H = np.array([x for r in rows for _ in range(3) for x in pfw.polarizations(r, np.arccos(rng.uniform(-1, 1)), rng.uniform(0, 6.28))]).astype(complex)
H /= np.linalg.norm(H, axis=1)[:, None]; C = H @ B[:K].conj().T; ov = lambda D: 1 - np.abs((C.conj() * D).sum(1)) / np.linalg.norm(C, axis=1) / np.linalg.norm(D, axis=1)
def grid(n):
    g = pfw.tbb.equal_snr_frequency_grid('@IAS_BANKS@/Multibanks/asd.npy', n_bins=n)['f_amp']
    return np.unique(np.clip(np.round((g - f[0]) / df).astype(int), 0, len(f) - 1))
def rep(name, ix, quad=False):
    if quad: D = (H[:, ix] * np.gradient(f[ix]) / df) @ B[:K, ix].conj().T
    else: D = H[:, ix] @ np.linalg.pinv(B[:, ix].T)[:K].T
    m = ov(D); print(f'BBH_{ib} {name:22s} n {len(ix):5d} mismatch median {np.median(m):.1e} max {m.max():.1e}', flush=True)
piv = sl.qr(B, mode='r', pivoting=True)[1][:NB]
for n in (500, 1000, 2000, 4000): g = grid(n); rep('f_amp quad', g, True); (len(g) >= NB) and rep('f_amp lsq', g)
rep('nodes', np.unique(np.r_[piv, np.interp(np.linspace(0, 1, NB // 2), np.linspace(0, 1, NB), np.sort(piv)).round().astype(int)]))
