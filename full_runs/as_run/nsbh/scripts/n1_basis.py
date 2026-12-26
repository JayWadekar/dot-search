"""N1: SVD basis size for the NSBH patch at one f_low. For each kind (P, P22, Z, Z22): train 8000 signals, test 2000,
SVD (Gram), projection effectualness of the first k vectors on the test set, maximized over time shifts (+-3 ms,
linear-free convention) and phase. K_x = smallest k with 1% quantile (sigma^3-weighted and unweighted) >= x.
Also a half-training basis (4000) and a wide time window (+-10 ms) check on a subset.
Usage: FLOW=.. MCW=.. python n1_basis.py KINDS(comma) [KMAX]"""
import os, sys, json, time
import numpy as np
import nfw
fw = nfw.fw
KINDS = sys.argv[1].split(','); KMAX = int(sys.argv[2]) if len(sys.argv) > 2 else 3000
NTR, NTE = int(os.environ.get('NTR', 8000)), 2000
T0 = time.time()
def log(*a):
    print(f'[{time.time()-T0:7.0f}s]', *a, flush=True)
KS = np.unique(np.r_[np.arange(10, 200, 10), np.arange(200, 600, 25), np.arange(600, KMAX + 1, 50)])
OFF = np.arange(-3e-3, 3e-3 + 1e-9, 2.5e-4)
out = {}
for kind in KINDS:
    bpath = f'{nfw.NPROJ}/cache/basis_{nfw.tag()}_{kind}_n{NTR}_k{KMAX}.npz'
    if os.path.exists(bpath):
        z = np.load(bpath); B, lam = z['B'], z['lam']
    else:
        W, _, _, _ = nfw.cached_signals('train', NTR, 11, kind); log(kind, 'train', W.shape)
        B, lam = fw.svd_basis(W, KMAX); np.savez(bpath, B=B, lam=lam)
        Bh, _ = fw.svd_basis(W[:NTR // 2], KMAX); del W
    H, sh, _, _ = nfw.cached_signals('test', NTE, 22, kind)
    w = sh ** 3 / np.sum(sh ** 3)
    ks = KS[KS <= len(B)]
    eff, _ = fw.projection_effectualness(H, B, nfw.F, ks, None, OFF)
    q01 = np.array([fw.weighted_quantile(eff[:, i], 0.01, w) for i in range(len(ks))])
    q01u = np.quantile(eff, 0.01, axis=0); med = np.median(eff, axis=0)
    def kat(x, q):
        i = np.nonzero(q >= x)[0]; return int(ks[i[0]]) if len(i) else None
    r = dict(ks=ks.tolist(), q01w=q01.tolist(), q01=q01u.tolist(), median=med.tolist(),
             K90=kat(0.90, q01), K95=kat(0.95, q01), K97=kat(0.97, q01), K99=kat(0.99, q01), K95u=kat(0.95, q01u))
    if 'Bh' in dir() and Bh is not None:
        effh, _ = fw.projection_effectualness(H, Bh, nfw.F, ks[ks <= len(Bh)], None, OFF)
        qh = np.array([fw.weighted_quantile(effh[:, i], 0.01, w) for i in range(effh.shape[1])])
        r['K95_half'] = kat(0.95, qh); r['K99_half'] = kat(0.99, qh)
        del Bh; Bh = None
    # wide time window on 300 test signals at the K95 basis
    if r['K95']:
        k = r['K95']; sub = np.arange(300)
        e3, _ = fw.projection_effectualness(H[sub], B[:k], nfw.F, [k], None, OFF)
        e10, _ = fw.projection_effectualness(H[sub], B[:k], nfw.F, [k], None, np.arange(-10e-3, 10e-3 + 1e-9, 2.5e-4))
        r['wide_window_gain_max'] = float((e10 - e3).max())
    out[kind] = r
    log(kind, {k_: r[k_] for k_ in r if k_.startswith('K') or k_.startswith('wide')})
    del H
fn = f'{nfw.NPROJ}/results/n1_{nfw.tag()}.json'
old = json.load(open(fn)) if os.path.exists(fn) else {}
old.update(out); json.dump(old, open(fn, 'w'), indent=1)
log('done')
