"""Q3: physical effectualness of an existing precessing library on the population test set used as injections
(cached P pop test n4000 seed 22, first NT signals), as precessing/scripts/p4_popeff.py (2048 extrinsic draws, +-5 ms),
but with the basis truncated to the first KT <= K components: modes = pool coefficients [:KT], compressed to rank r.
Truncation is exact: the pool stores coefficients on the K=100 basis, so [:KT] is the projection onto the first KT
basis vectors (the library POINTS stay those placed at K).
Usage (POP=1): q3_libeff.py IB PS K r KT NT"""
import os, sys, time
import numpy as np
sys.path.insert(0, '@RUNS@/precessing/scripts')
import pfw, pmsl
fw = pfw.fw
IB, PS, K, r, KT, NT = int(sys.argv[1]), sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6])
BS = '' if IB == 7 else f'_BBH{IB}'
T0 = time.time()
z = np.load(f'{pfw.PPROJ}/cache/pool_BBH_{IB}_P_{PS}.npz')
lib = np.load(f'{pfw.PPROJ}/results/p2y{BS}_lib_P_{PS}_K{K}_r{r}_theta0.95.npy')
M = pmsl.modes_from_pool(z['C'][lib][:, :, :KT], z['iota'], z['phi']); Q, W, _ = pmsl.compress(M, r); del M
B, _ = pfw.cached_basis(IB, 8000, 12, 800, True); BK = B[:KT]
fw._init_worker(IB, 0); f = fw._G['f']
from threadpoolctl import threadpool_limits
threadpool_limits(int(os.environ.get('NTHR', 8)))   # init_worker limits BLAS to 1 thread
rng = np.random.default_rng(17)
_ = fw.draw_extrinsic(256, rng); cev = pmsl.ext_coeffs(fw.draw_extrinsic(2048, rng))   # same draws as p4_popeff
H, sh, rh, eh = pfw.cached_signals(IB, 'test', 4000, 22, True); H, sh = H[:NT], sh[:NT]
taus_t = np.arange(-5e-3, 5e-3 + 1e-9, 2.5e-4)
Cs = np.stack([c for _, c in fw.shifted_coeffs(H, BK, f, taus_t)]).astype(np.complex128)
def wnorm(j, c):
    w = c @ W[j]; return (w / np.linalg.norm(w, axis=1, keepdims=True)).conj().T
nl = len(lib); Wn = np.stack([wnorm(j, cev) for j in range(nl)])
QH = np.ascontiguousarray(Q.reshape(-1, Q.shape[2]).conj().T)                   # K x (J r)
phys = np.zeros(NT); free = np.zeros(NT)
for c0 in range(0, NT, 50):
    Cc = Cs[:, c0:c0 + 50]
    Y = (Cc.reshape(-1, Cc.shape[2]) @ QH).reshape(Cc.shape[0], Cc.shape[1], -1, Q.shape[1]).transpose(1, 0, 2, 3)
    f2 = (np.abs(Y) ** 2).sum(axis=3)
    free[c0:c0 + 50] = np.sqrt(f2.max(axis=(1, 2)))
    for i in range(Cc.shape[1]):
        fl = f2[i].ravel(); best = 0.
        for o in np.argsort(-fl):
            if fl[o] <= best ** 2:
                break
            t, jj = divmod(o, nl); best = max(best, np.abs(Y[i, t, jj] @ Wn[jj]).max())
        phys[c0 + i] = best
od = '@RUNS@/pareto/results/libeff'; os.makedirs(od, exist_ok=True)
np.savez(f'{od}/BBH{IB}_P_{PS}_K{K}_r{r}_KT{KT}_n{NT}.npz', phys=phys, free=free, sigma=sh, J=nl)
w3 = sh ** 3
print(f'BBH{IB} J={nl} r={r} KT={KT}: phys med {np.median(phys):.3f} q01 {np.quantile(phys,.01):.3f} q01w {fw.weighted_quantile(phys,.01,w3):.3f} '
      f'| free q01w {fw.weighted_quantile(free,.01,w3):.3f}  {time.time()-T0:.0f}s', flush=True)
