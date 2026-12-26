"""N30: local optimization of the physical orientation fit (precessing NSBH library, n24 construction) on a subset of
test injections (SEL = .npy of injection indices, e.g. those with phys2048 < 0.94). Per injection: free fit and the
NE = 2048-draw physical fit exactly as n24 (rng 98); then, for the (time, point) pairs ranked by free fit (bounded by it),
Nelder-Mead over (iota, phi_ref, alpha) with F+ + i Fx = e^{i alpha} (the amplitude drops out of the normalized overlap),
started from the best of the 2048 draws for that pair and from NSTART random draws.
Output results/n30_physopt_<tag>_<TAG>.npz (idx, free, phys2048, physopt) and the 1% quantile with the n24 base values
(BASE = n24 npz) replaced on SEL.  Usage: as n24 + SEL=.. BASE=.. python n30_physopt.py NP K r NINJ TAG"""
import os, sys, json, time
from scipy.optimize import minimize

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
SEL = np.load(os.environ['SEL']); sel = SEL; w = sh[sel] ** 3 * rho[sel] ** -2
tm = np.arange(-Mw, Mw + 1) * nfw.DT; E = np.exp(2j * np.pi * np.outer(tm, nfw.F)).astype(np.complex64); nt = len(tm)
BK = np.load(f'{nfw.NPROJ}/cache/basis_{nfw.tag()}_P_n8000_k3000.npz')['B'][:K]; BH = np.ascontiguousarray(BK.conj().T.astype(np.complex64))
Zall = np.zeros((len(sel), nt, K), np.complex64)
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

CE2x = fw.draw_extrinsic(2048, np.random.default_rng(98)); CE2 = pmsl.ext_coeffs(CE2x)
NSTART = int(os.environ.get('NSTART', 4)); NPAIR = int(os.environ.get('NPAIR', 40))
def cvec(x):
    i, p, al = x; Y = pmsl.ylm(np.array([i]), np.array([p]))[0]
    return np.r_[0.5 * np.exp(1j * al) * Y, 0.5 * np.exp(-1j * al) * Y.conj()]
def ov(y, Wj, c):
    v = c @ Wj; return float(np.abs(y @ v.conj()) / np.sqrt((np.abs(v) ** 2).sum()))
ALPHA0 = np.angle(CE2x[:, 2] + 1j * CE2x[:, 3])
out = dict(idx=sel, free=np.zeros(len(sel)), phys2048=np.zeros(len(sel)), physopt=np.zeros(len(sel)))
rg = np.random.default_rng(5)
for a in range(len(sel)):
    Y = (Zall[a] @ QH).reshape(nt, J, R); fr = np.sqrt((np.abs(Y) ** 2).sum(2)); out['free'][a] = fr.max()
    tt, jj = np.nonzero(fr > 0.9 * fr.max()); o = np.argsort(-fr[tt, jj]); tt, jj = tt[o], jj[o]
    uj = np.unique(jj); V = np.einsum('ei,jir->jre', CE2, W[uj]); V = V.conj() / np.sqrt((np.abs(V) ** 2).sum(1))[:, None]
    P2 = np.abs(np.einsum('nr,nre->ne', Y[tt, jj], V[np.searchsorted(uj, jj)]))   # pairs x 2048
    out['phys2048'][a] = best = P2.max()
    for k in range(min(NPAIR, len(tt))):
        if fr[tt[k], jj[k]] <= best:
            break
        y, Wj = Y[tt[k], jj[k]], W[jj[k]]
        x0s = [np.r_[CE2x[P2[k].argmax(), :2], ALPHA0[P2[k].argmax()]]] + [np.r_[np.arccos(rg.uniform(-1, 1)), rg.uniform(0, 2 * np.pi), rg.uniform(-np.pi, np.pi)] for _ in range(NSTART)]
        for x0 in x0s:
            r_ = minimize(lambda x: -ov(y, Wj, cvec(x)), x0, method='Nelder-Mead', options=dict(xatol=1e-4, fatol=1e-6, maxiter=400))
            best = max(best, -r_.fun)
    out['physopt'][a] = best
    if a % 20 == 0:
        log('inj', a, 'free', round(out['free'][a], 4), 'phys2048', round(out['phys2048'][a], 4), 'opt', round(best, 4))
TAGO = f"{nfw.tag()}_{TAG}"
np.savez(f'{nfw.NPROJ}/results/n30_physopt_{TAGO}.npz', **out)
zb = np.load(os.environ['BASE']); f2 = zb['ff2'].copy(); wb = zb['w']; f2n = f2.copy(); f2n[sel] = np.maximum(f2[sel], out['physopt'])
def wq(x, ww, q=0.01):
    o = np.argsort(x); c = np.cumsum(ww[o]) / ww.sum(); return float(x[o][np.searchsorted(c, q)])
res = dict(n=len(sel), check_phys2048_maxdiff=float(np.abs(out['phys2048'] - f2[sel]).max()), q01_base=wq(f2, wb), q01_opt=wq(f2n, wb),
           q01_free=wq(zb['ffree'], wb), mean_gain=float((out['physopt'] - out['phys2048']).mean()), ff3_base=float((wb * f2 ** 3).sum() / wb.sum()),
           ff3_opt=float((wb * f2n ** 3).sum() / wb.sum()))
log(res); json.dump(res, open(f'{nfw.NPROJ}/results/n30_physopt_{TAGO}.json', 'w'), indent=1)
