"""N24: library effectualness on the test injections (n11 construction: harness frame, +-40-sample window, free rank-r
fit and physical fit at the NE = 2048 extrinsic draws of n11; FF22 from n12), for the n3 library plus the points added
by n23 (ADD = path(s) of n23 outputs, comma-separated; empty = n3 library only, which reproduces n11). Optional NEX: extra physical fit
with NEX extrinsic draws (rng 97) to measure the extrinsic-sampling lever. sigma^3-weighted 1% quantile with a
bootstrap over injections, overall and for the corner (q < 0.08, |chi1| > 0.4).
Usage: FLOW=.. MC0=.. MCW=.. THETA=.. [LIB=subset.npy] [ADD=..] [NEX=..] python n24_ff_lib.py NP K r NINJ TAG"""
import os, sys, json, time
import numpy as np
sys.path.insert(0, '@RUNS@/precessing/scripts')
import pmsl  # noqa: E402
import nfw  # noqa: E402
fw = nfw.fw
NP, K, R, NINJ = (int(a) for a in sys.argv[1:5]); TAG = sys.argv[5]; THETA = os.environ.get('THETA', '0.95')
ADD = os.environ.get('ADD', ''); NEX = int(os.environ.get('NEX', 0))
NEXSEL = os.environ.get('NEXSEL', '')   # optional .npy of injection positions: only these get the NEX fit (others ffx = ff2)
T0 = time.time()
def log(*a):
    print(f'[{time.time()-T0:7.0f}s]', *a, flush=True)
PSUF = f'{nfw.tag()}_P_n{NP}_K{K}_no48'; Mw = 40
H, sh, rows, _ = nfw.cached_signals('test', 2000, 22, 'P')
H2, sh2, rows2, _ = nfw.cached_signals('test', 2000, 23, 'P')
H = np.concatenate([H, H2]); sh = np.concatenate([sh, sh2]); rows = np.concatenate([rows, rows2]); del H2
rng = np.random.default_rng(7); n = len(H)
u = rng.uniform(size=n); rho = 1 / (1 / 4.0 - u * (1 / 4.0 - 1 / 40.0)); tau0 = rng.uniform(0, nfw.DT, n)
sel = np.arange(NINJ); w = sh[sel] ** 3 * rho[sel] ** -2
tm = np.arange(-Mw, Mw + 1) * nfw.DT; E = np.exp(2j * np.pi * np.outer(tm, nfw.F)).astype(np.complex64); nt = len(tm)
BK = np.load(f'{nfw.NPROJ}/cache/basis_{nfw.tag()}_P_n8000_k3000.npz')['B'][:K]; BH = np.ascontiguousarray(BK.conj().T.astype(np.complex64))
Zall = np.zeros((NINJ, nt, K), np.complex64)
for a, i in enumerate(sel):
    Zall[a] = (E * (H[i] * np.exp(-2j * np.pi * nfw.F * tau0[i])).astype(np.complex64)[None]) @ BH
del H
z = np.load(f'{nfw.NPROJ}/cache/pool_{PSUF}.npz')
lib = np.load(os.environ.get('LIB') or f'{nfw.NPROJ}/results/n3_lib_{PSUF}_r{R}_theta{THETA}.npy')
Q, W, _ = pmsl.compress(pmsl.modes_from_pool(z['C'][lib], z['iota'], z['phi']), R); del z
nadd = 0
for ADD1 in [x for x in ADD.split(',') if x]:          # ADD may list several n23 outputs (comma-separated)
    A = np.load(ADD1)
    for fi, pf in enumerate(A['files']):
        idx = A[f'pool{fi}']
        if len(idx):
            zz = np.load(str(pf)); Q_, W_, _ = pmsl.compress(pmsl.modes_from_pool(zz['C'][idx], zz['iota'], zz['phi']), R)
            Q = np.concatenate([Q, Q_]); W = np.concatenate([W, W_]); nadd += len(idx); del zz
J = len(Q); log('library', J, 'added', nadd)
QH = np.ascontiguousarray(Q.reshape(J * R, K).conj().T.astype(np.complex64))
CE2 = pmsl.ext_coeffs(fw.draw_extrinsic(2048, np.random.default_rng(98)))
CEX = pmsl.ext_coeffs(fw.draw_extrinsic(NEX, np.random.default_rng(97))) if NEX else None
ffree, ff2, ffx = np.zeros(NINJ), np.zeros(NINJ), np.zeros(NINJ)
NSET = set(np.load(NEXSEL).tolist()) if NEXSEL else set()
def phys(Y, tt, jj, CE):
    uj = np.unique(jj); best = 0.; CH = int(max(128, min(4096, 2e6 / len(uj))))   # bounded memory for many points
    for c0 in range(0, len(CE), CH):
        w2 = np.einsum('ei,jir->jre', CE[c0:c0 + CH], W[uj]); w2 = w2.conj() / np.sqrt((np.abs(w2) ** 2).sum(1))[:, None]
        best = max(best, float(np.abs(np.einsum('nr,nre->ne', Y[tt, jj], w2[np.searchsorted(uj, jj)])).max()))
    return best
for a in range(NINJ):
    Y = (Zall[a] @ QH).reshape(nt, J, R); fr = np.sqrt((np.abs(Y) ** 2).sum(2)); ffree[a] = fr.max()
    tt, jj = np.nonzero(fr > 0.9 * fr.max())
    ff2[a] = phys(Y, tt, jj, CE2)
    if NEX and (not NEXSEL or a in NSET):
        ffx[a] = max(ff2[a], phys(Y, tt, jj, CEX))
    elif NEX:
        ffx[a] = ff2[a]
    if a % 500 == 0:
        log('inj', a)
f22 = np.load(f'{nfw.NPROJ}/results/n12_ff22_{nfw.tag()}.npz'); ff22 = f22['ff22'][np.searchsorted(f22['idx'], sel)]
def wq(x, ww, q=0.01):
    o = np.argsort(x); c = np.cumsum(ww[o]) / ww.sum(); return float(x[o][np.searchsorted(c, q)])
def stat(x, m):
    if not m.any():                     # e.g. the Mc 4 corner (q < 0.08) is empty at Mc 2.4
        return dict(q01=float('nan'), std=float('nan'), median=float('nan'))
    r = np.random.default_rng(1); xs, ws = x[m], w[m]
    bs = [wq(xs[s], ws[s]) for s in (r.integers(0, len(xs), len(xs)) for _ in range(300))]
    return dict(q01=wq(xs, ws), std=float(np.std(bs)), median=float(np.median(xs)))
np.savez(f'{nfw.NPROJ}/results/n24_ff_{nfw.tag()}_{TAG}' + (f'_nex{NEX}' if NEX else '') + '.npz', ffree=ffree, ff2=ff2, ffx=ffx, w=w)   # raw fits first (overwritten below)
q_ = rows[sel, 1] / rows[sel, 0]; a1 = np.linalg.norm(rows[sel, 2:5], axis=1); corner = (q_ < 0.08) & (a1 > 0.4)
res = dict(tag=nfw.tag(), TAG=TAG, J=J, added=nadd, ninj=NINJ, corner_weight=float(w[corner].sum() / w.sum()))
for lab, x in [('free', ffree), ('phys2048', ff2), ('ff22', ff22)] + ([(f'phys{NEX}', ffx)] if NEX else []):
    res[lab] = dict(all=stat(x, np.ones(NINJ, bool)), corner=stat(x, corner), noncorner=stat(x, ~corner))
    log(f"{lab:9s} 1% q all {res[lab]['all']['q01']:.3f} +- {res[lab]['all']['std']:.3f} | corner {res[lab]['corner']['q01']:.3f} | rest {res[lab]['noncorner']['q01']:.3f}")
res['pred_vt_ratio'] = float(np.sum(w * ff2 ** 3) / np.sum(w * ff22 ** 3))
json.dump(res, open(f'{nfw.NPROJ}/results/n24_ff_{nfw.tag()}_{TAG}' + (f'_nex{NEX}' if NEX else '') + '.json', 'w'), indent=1)
np.savez(f'{nfw.NPROJ}/results/n24_ff_{nfw.tag()}_{TAG}' + (f'_nex{NEX}' if NEX else '') + '.npz', ffree=ffree, ff2=ff2, ffx=ffx, ff22=ff22, w=w, corner=corner)
