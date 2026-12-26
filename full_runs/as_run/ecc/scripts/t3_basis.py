"""T3: SVD basis of the TEOB-Dali TP training signals (BBH_2, POP=1, 8000, seed 12) and capture of the TP test signals (seed 23)
vs K, by e bin; also the capture of the same signals by the quasi-circular precessing basis (precessing/cache basis_BBH_2_P_n8000_s12_k800,
the J = 4989 library's basis, K = 100)."""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tew
fw = tew.fw; E = tew.EPROJ
BF = f'{E}/cache/basis_BBH_2_TP_pop_e0.4_f10{tew.GS}_n8000_s12_k400.npz'
if not os.path.exists(BF):
    W = tew.cached_signals(2, 'train', 8000, 12)[0]; B, lam = fw.svd_basis(W, 400); del W; np.savez(BF, B=B, lam=lam, commit=tew.COMMIT)
B = np.load(BF)['B']
W, sg, rows, _ = tew.cached_signals(2, 'test', 2000, 23); w = sg ** 3; e = rows[:, 8]
def wq(x, ww, q=0.01):
    o = np.argsort(x); c = np.cumsum(ww[o]) / ww.sum(); return float(x[o][np.searchsorted(c, q)])
C = W @ B.conj().T; res = {'TP': {}, 'P_basis': {}}
for k in (60, 80, 100, 150, 200, 250, 300, 400):
    cp = np.sqrt((np.abs(C[:, :k]) ** 2).sum(1)); res['TP'][k] = dict(q01w=wq(cp, w), median=float(np.median(cp)),
        q01w_e_gt_0p3=wq(cp[e > 0.3], w[e > 0.3]), q01w_e_lt_0p1=wq(cp[e < 0.1], w[e < 0.1]))
    print('TP basis K', k, res['TP'][k], flush=True)
BP = np.load('@RUNS@/precessing/cache/basis_BBH_2_P_n8000_s12_k800.npz')['B']
CP = W @ BP.conj().T
for k in (100, 200, 400):
    cp = np.sqrt((np.abs(CP[:, :k]) ** 2).sum(1)); res['P_basis'][k] = dict(q01w=wq(cp, w), median=float(np.median(cp)),
        q01w_e_gt_0p3=wq(cp[e > 0.3], w[e > 0.3]), q01w_e_lt_0p1=wq(cp[e < 0.1], w[e < 0.1]))
    print('P (quasi-circular XPHM) basis K', k, res['P_basis'][k], flush=True)
json.dump(res, open(f'{E}/results/t3_basis.json', 'w'), indent=1)
