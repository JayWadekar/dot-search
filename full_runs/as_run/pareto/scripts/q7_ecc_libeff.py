"""Q7: physical effectualness of the existing eccentric library (ecc/ e4, K=80, r, theta 0.95) on the 2000 E pop test
signals (seed 22) with the basis truncated to the first KT components (pool stores K=120 coefficients; [:KT] is the exact
projection; library points unchanged). Same draws and definition as ecc/scripts/e4_place.py (2048 (orientation, ell_n)
draws, +-5 ms). Run with python.  Usage: POP=1 q7_ecc_libeff.py r KT"""
import os, sys, time
import numpy as np
sys.path.insert(0, '@RUNS@/ecc/scripts')
import esw
fw = esw.fw; pmsl = esw.pmsl
r, KT = int(sys.argv[1]), int(sys.argv[2])
IB = esw.IB                                               # env IB (4 default; 2 = BBH_2 library, ecc NOTES B0-B3)
PF, K0 = {4: ('pool_BBH_4_E_bE_pop_e0.4_n10000_K120_nl16.npz', 80), 2: ('pool_BBH_2_E_bE_pop_e0.4_n10000_K160_nl16.npz', 150)}[IB]
tag = PF.replace('.npz', '')
T0 = time.time()
lib = np.load(f'{esw.EPROJ}/results/e4_lib_{tag}_K{K0}_r{r}_theta0.95.npy')
C = np.load(f'{esw.EPROJ}/cache/{PF}')['C'][lib][..., :KT].astype(np.complex128)
n, NL = C.shape[:2]
Q, W, _ = pmsl.compress(C.reshape(n, NL * 42, KT), r); W = W.reshape(n, NL, 42, r); del C
B, _ = esw.cached_basis(IB, 8000, 12, 400, 'E'); BK = B[:KT]
esw.init_worker(IB); f = esw._G['f']
from threadpoolctl import threadpool_limits
threadpool_limits(int(os.environ.get('NTHR', 8)))   # init_worker limits BLAS to 1 thread
rng = np.random.default_rng(17)
def draws(m):
    return pmsl.ext_coeffs(fw.draw_extrinsic(m, rng)), rng.integers(0, NL, m)
_ = draws(256); cev, nev = draws(2048)
esw.pfw.POP = True
H, sh, rh, eh = esw.cached_signals(IB, 'test', 2000, 22, 'E')
taus_t = np.arange(-5e-3, 5e-3 + 1e-9, 2.5e-4)
Cs = np.stack([c for _, c in fw.shifted_coeffs(H, BK, f, taus_t)]).astype(np.complex128)
def wnorm(j):
    w = np.einsum('ea,ear->er', cev, W[j][nev]); return (w / np.linalg.norm(w, axis=1, keepdims=True)).conj().T
Wn = np.stack([wnorm(j) for j in range(n)])
QH = np.ascontiguousarray(Q.reshape(-1, Q.shape[2]).conj().T)                   # K x (J r)
phys = np.zeros(len(H)); free = np.zeros(len(H))
for c0 in range(0, len(H), 100):
    Cc = Cs[:, c0:c0 + 100]
    Y = (Cc.reshape(-1, Cc.shape[2]) @ QH).reshape(Cc.shape[0], Cc.shape[1], -1, Q.shape[1]).transpose(1, 0, 2, 3)
    f2 = (np.abs(Y) ** 2).sum(axis=3)
    free[c0:c0 + 100] = np.sqrt(f2.max(axis=(1, 2)))
    for i in range(Cc.shape[1]):
        fl = f2[i].ravel(); best = 0.
        for o in np.argsort(-fl):
            if fl[o] <= best ** 2:
                break
            t, jj = divmod(o, n); best = max(best, np.abs(Y[i, t, jj] @ Wn[jj]).max())
        phys[c0 + i] = best
od = '@RUNS@/pareto/results/libeff'; os.makedirs(od, exist_ok=True)
np.savez(f'{od}/ecc_BBH{IB}_E_K{K0}_r{r}_KT{KT}_n2000.npz', phys=phys, free=free, sigma=sh, e=rh[:, 4], J=n)
print(f'ecc r{r} KT{KT} J{n}: phys q01 {np.quantile(phys,.01):.3f} q01w {fw.weighted_quantile(phys,.01,sh**3):.3f} {time.time()-T0:.0f}s', flush=True)
