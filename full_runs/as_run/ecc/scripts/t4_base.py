"""T4: baselines on the TEOB-Dali eccentric-precessing-HM (TP) test signals at BBH_2 (POP=1, seed SEED, 2000):
(lib) quasi-circular precessing MargSVD library (IMRPhenomXPHM; precessing/results/p2y_BBH2_lib_P_n24000_K100_no48_K100_r8_theta0.95,
J 4989, basis P k800 K100, r 8), physical fit at 2048 extrinsic draws as p2_place2 (same rng sequence), +-5 ms;
(bank) IAS-HM production bank 2_0,2_1,2_2,3_1,3_2 (1934 templates, 3 mode filters), prod_effectualness.
Outputs ecc/results/t4_base_s<SEED>_<WHAT>.npz and printed sigma^3-weighted 1% quantiles by e bin.  Usage: python t4_base.py SEED lib|bank"""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tew
pfw, pmsl, fw = tew.pfw, tew.pmsl, tew.fw
SEED, WHAT = int(sys.argv[1]), sys.argv[2]; PP = '@RUNS@/precessing'
W, sg, rows, _ = tew.cached_signals(2, 'test', 2000, SEED); w3 = sg ** 3; e = rows[:, 8]
fw._init_worker(2, 0); f = fw._G['f']

if int(os.environ.get('NBLAS', 1)) > 1:   # fw._init_worker sets threadpool_limits(1) (fork workers); restore BLAS threads in the main process
    from threadpoolctl import threadpool_limits; threadpool_limits(int(os.environ['NBLAS']))
if WHAT == 'lib':
    K, r = 100, 8
    lib = np.load(f'{PP}/results/p2y_BBH2_lib_P_n24000_K100_no48_K100_r8_theta0.95.npy')
    z = np.load(f'{PP}/cache/pool_BBH_2_P_n24000_K100_no48.npz')
    M = pmsl.modes_from_pool(z['C'][lib, :, :K], z['iota'], z['phi']); Q, Wm, _ = pmsl.compress(M, r); del M, z
    BK = np.load(f'{PP}/cache/basis_BBH_2_P_n8000_s12_k800.npz')['B'][:K]
    rng = np.random.default_rng(17); fw.draw_extrinsic(256, rng); cev = pmsl.ext_coeffs(fw.draw_extrinsic(2048, rng))
    Wn = np.stack([(lambda w_: (w_ / np.linalg.norm(w_, axis=1, keepdims=True)).conj().T)(cev @ Wm[j]) for j in range(len(lib))])
    taus = np.arange(-5e-3, 5e-3 + 1e-9, 2.5e-4)
    Cs = np.stack([c for _, c in fw.shifted_coeffs(W, BK, f, taus)]).astype(np.complex128)
    free, phys = np.zeros(len(W)), np.zeros(len(W))
    for c0 in range(0, len(W), 50):
        Y = np.einsum('tnk,jrk->ntjr', Cs[:, c0:c0 + 50], Q.conj()); f2 = (np.abs(Y) ** 2).sum(3); free[c0:c0 + 50] = np.sqrt(f2.max((1, 2)))
        for i in range(len(f2)):
            fl = f2[i].ravel(); best = 0.
            for o in np.argsort(-fl):
                if fl[o] <= best ** 2:
                    break
                t, jj = divmod(o, len(lib)); best = max(best, np.abs(Y[i, t, jj] @ Wn[jj]).max())
            phys[c0 + i] = best
        print(c0, 'median phys', np.median(phys[:c0 + 50]), flush=True)
    out = dict(phys=phys, free=free)
else:
    sys.path.insert(0, f'{PP}/scripts')
    from prod_filters import prod_effectualness
    P = np.concatenate([np.load(f'{PP}/cache/prodfilt_BBH_{s}.npy') for s in ('2_0', '2_1', '2_2', '3_1', '3_2')])
    eHM, e22, bj = prod_effectualness(W, P, f); out = dict(phys=eHM, e22=e22, best=bj)
def wq(x, ww, q=0.01):
    o = np.argsort(x); c = np.cumsum(ww[o]) / ww.sum(); return float(x[o][np.searchsorted(c, q)])
res = {}
for lab, m in [('all', e >= 0), ('e<0.1', e < 0.1), ('0.1-0.2', (e >= 0.1) & (e < 0.2)), ('0.2-0.3', (e >= 0.2) & (e < 0.3)), ('e>0.3', e >= 0.3)]:
    x = out['phys']; res[lab] = dict(n=int(m.sum()), q01w=wq(x[m], w3[m]), median=float(np.median(x[m])), eff3_w=float((w3[m] * x[m] ** 3).sum() / w3[m].sum()))
    print(WHAT, lab, res[lab], flush=True)
np.savez(f'{tew.EPROJ}/results/t4_base_s{SEED}_{WHAT}.npz', rows=rows, sigma=sg, **out); json.dump(res, open(f'{tew.EPROJ}/results/t4_base_s{SEED}_{WHAT}.json', 'w'), indent=1)
