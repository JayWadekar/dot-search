"""F5: complete library build for one chirp-mass tile of a BBH bank, precessing (IMRPhenomXPHM), population masses q > 0.2, isotropic spins.
 1 basis: NTR direct signals, SVD; K = smallest multiple of 25 with sigma^3-weighted 1% sqrt-capture >= KCAP on NTE held-out signals
 2 candidates: XPHM at NN interpolation nodes, 48 orientations -> 42 x K mode matrix -> rank-8 Q, W + 8 random-orientation representatives
   (worker keeps only these); candidate rejected if the node fit leaves > RES of the power of any orientation (norm > 5% of max) unexplained
 3 greedy placement at match THETA (time +-3 ms, 256 orientations), only pairs with |dln Mc| < WIN and zero-shift free match > PRE (can only over-place)
 4 effectualness of the NTE held-out signals (time +-5 ms, 2048 orientations). CPU time from getrusage (self + children).
Usage: python f5_tile.py IB MC0 MC1 NCAND NAME ; env NCORES NTH WIN KCAP THETA NTR NTE RES"""
import os, sys, json, time, resource
for v in ('OMP', 'OPENBLAS', 'MKL'): os.environ.setdefault(f'{v}_NUM_THREADS', os.environ.get('NTH', '12'))
P = '@RUNS@'; sys.path.insert(0, f'{P}/precessing/scripts')
import numpy as np, scipy.linalg as sl, multiprocessing as mp, pfw, pmsl
from threadpoolctl import threadpool_limits
fw = pfw.fw; ib, NC, NAME = int(sys.argv[1]), int(sys.argv[4]), sys.argv[5]; MC0, MC1 = map(float, sys.argv[2:4]); E = lambda k, d: type(d)(os.environ.get(k, d))
NCO, NTH, WIN, KCAP, THETA, NTR, NTE, RES = E('NCORES', 32), E('NTH', 12), E('WIN', 0.), E('KCAP', .99), E('THETA', .95), E('NTR', 8000), E('NTE', 2000), E('RES', .03)
ROT = None   # f6_add: node-fit coefficients -> coefficients in a saved basis
R, NREP, NO, PRE = 8, 8, 48, .5; T0 = time.time(); out = dict(ib=ib, mc=[MC0, MC1], ncand=NC, win=WIN, theta=THETA, cpu={})
def shm(shape, dt):   # shared anonymous memory: counted once against the commit limit, not once per forked worker
    import mmap; return np.frombuffer(mmap.mmap(-1, int(np.prod(shape)) * np.dtype(dt).itemsize), dt).reshape(shape)
def cpu(): return sum(getattr(resource.getrusage(w), a) for w in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN) for a in ('ru_utime', 'ru_stime')) / 3600
def log(*a): print(f'[{time.time() - T0:6.0f}s {cpu():6.2f} core-h]', *a, flush=True)
_c = [0.]
def stage(k): out['cpu'][k] = round(cpu() - _c[0], 3); _c[0] = cpu(); json.dump(out, open(f'{P}/fastbank/results/f5_{NAME}.json', 'w'), indent=1)
k = np.arange(NO) + .5; IOTA = np.arccos(1 - 2 * k / NO); PHI = (np.pi * (1 + 5 ** .5) * k) % (2 * np.pi); Y = pmsl.ylm(IOTA, PHI); PA, PB = np.linalg.pinv(Y), np.linalg.pinv(Y.conj())
z = np.load(pfw.POP_FILE, allow_pickle=True); p, bb = z['input_pars'], z['bank_ids']; lmc = lambda r: np.log((r[:, 0] * r[:, 1]) ** .6 / (r[:, 0] + r[:, 1]) ** .2)
MC = np.exp(lmc(p)); ok = np.nonzero((bb == ib) & (p[:, 1] / p[:, 0] > pfw.Q_MIN))[0]
def rows(which, n, seed):
    i = ok[0::2] if which == 'train' else ok[1::2]; i = i[(MC[i] >= MC0) & (MC[i] < MC1)]; g = np.random.default_rng(seed)
    r = np.c_[p[g.choice(i, n, replace=n > len(i)), :2], pfw.draw_spins(n, g).reshape(n, 6)]; return r, fw.draw_extrinsic(n, g)
def gen(which, n, seed):
    r, e = rows(which, n, seed)
    with mp.get_context('fork').Pool(NCO, initializer=pfw.init_worker, initargs=(ib,)) as pl:
        W = None; s = np.empty(n)
        for j, o in enumerate(pl.imap(pfw._sig_one, list(zip(r, e)), chunksize=8)):
            if W is None: W = shm((n, len(o[0])), np.complex64)
            W[j], s[j] = o
    return W, s, r
def cand(a):
    i, r = a; lal, ls, G = pfw._G['lal'], pfw._G['ls'], pfw._G; d = dict(pfw.tbb.DEFAULT_PAR_DIC); d.update(m1=r[0], m2=r[1], s1z=r[4], s2z=r[7], iota=1.0)
    fs = lal.CreateREAL8Sequence(len(FN)); fs.data = FN; w = WN * np.exp(-1j * fw.linear_free_slope(G['bank'], d) * FN); H = np.zeros((2, NO, len(FN)), complex)
    try:
        for o in range(NO):
            q = lal.CreateDict(); ls.SimInspiralWaveformParamsInsertPhenomXPrecVersion(q, pfw.PREC_VERSION)
            x, y = ls.SimInspiralChooseFDWaveformSequence(PHI[o], r[0] * lal.MSUN_SI, r[1] * lal.MSUN_SI, *map(float, r[2:8]), pfw.F_REF, 1e6 * lal.PC_SI, IOTA[o], q, G['apx'], fs)
            H[0, o], H[1, o] = x.data.data * w, y.data.data * w
    except Exception: return None
    X = H.reshape(2 * NO, -1); D = X @ PI.T; pw = (np.abs(X) ** 2).sum(1); rs = (np.abs(X - D @ BN) ** 2).sum(1) / pw; res = rs[pw > .0025 * pw.max()].max()
    D = D if ROT is None else D @ ROT; hp, hc = D[:NO, :K], D[NO:, :K]; M = np.concatenate([PA @ (hp - 1j * hc), PB @ (hp + 1j * hc)]); U, s, vh = np.linalg.svd(M, full_matrices=False)
    c = pmsl.ext_coeffs(fw.draw_extrinsic(NREP, np.random.default_rng([17, i]))); V = c @ M; V /= np.linalg.norm(V, axis=1)[:, None]
    return vh[:R].astype(np.complex64), (U[:, :R] * s[:R]).astype(np.complex128), V.astype(np.complex64), res, 1 - (s[:R] ** 2).sum() / (s ** 2).sum()
def wq(x, w, q=.01): o = np.argsort(x); return float(x[o][np.searchsorted(np.cumsum(w[o]) / w.sum(), q)])
def wnorm(W, c): w = c @ W; return (w / np.linalg.norm(w, axis=1)[:, None]).conj().T.astype(np.complex64)
def ev(i):
    f0 = np.sqrt((np.abs(np.tensordot(QL.conj(), Cs[NTAU // 2, i], (2, 0))) ** 2).sum(1)); c = np.nonzero(f0 > min(PRE, .8 * f0.max()))[0]
    y = np.einsum('tk,jrk->tjr', Cs[:, i], QL[c].conj()); fr = np.sqrt((np.abs(y) ** 2).sum(2)).ravel(); best = 0.
    for o in np.argsort(-fr):
        if fr[o] <= best: break
        t, j = divmod(o, len(c)); best = max(best, np.abs(y[t, j] @ wnorm(WL[c[j]], cev)).max())
    return fr.max(), best
if __name__ == '__main__':
    Wt, sg, rt = gen('test', NTE, 42); W, _, _ = gen('train', NTR, 41); log('signals', W.shape); pfw.init_worker(ib); threadpool_limits(NTH); f, wt = pfw._G['f'], pfw._G['wt']; w3 = np.where(sg < 5 * np.median(sg), sg ** 3, 0); out['loud_outliers'] = int((w3 == 0).sum())   # broken XPHM waveforms: far louder than physical
    B, _ = fw.svd_basis(W, min(1200, NTR // 3)); del W; cs = np.sqrt(np.cumsum(np.abs(Wt @ B.conj().T) ** 2, 1)); ks = np.arange(25, len(B) + 1, 25); cap = np.array([wq(cs[:, q - 1], w3) for q in ks])
    K = int(ks[np.argmax(cap >= KCAP)]) if (cap >= KCAP).any() else len(B); NB = min(len(B), max(200, 4 * K)); out.update(K=K, NB=NB, K98=int(ks[np.argmax(cap >= .98)]), capK=float(cap[ks == K][0]))
    B = B[:NB].astype(complex); piv = sl.qr(B, mode='r', pivoting=True)[1][:NB]; nd = np.unique(np.r_[piv, np.interp(np.linspace(0, 1, NB // 2), np.linspace(0, 1, NB), np.sort(piv)).round().astype(int)])
    BN = B[:, nd].copy(); PI = np.linalg.pinv(BN.T); FN, WN = f[nd].copy(), wt[nd].copy(); B = B[:K].copy(); log('K', K, 'NB', NB, 'nodes', len(nd)); out['nodes'] = len(nd); stage('basis')
    tt = np.arange(-5e-3, 5e-3 + 1e-9, 2.5e-4); NTAU = len(tt); Cs = np.stack([(Wt * np.exp(2j * np.pi * f * t)[None].astype(np.complex64)) @ B.conj().T.astype(np.complex64) for t in tt]); del Wt
    rc, _ = rows('train', NC, 43); rc = rc[np.argsort(lmc(rc))]; Q = shm((NC, R, K), np.complex64); Wm = shm((NC, 42, R), complex); V = shm((NC, NREP, K), np.complex64); res = np.full(NC, np.inf); r8 = np.zeros(NC)
    with mp.get_context('fork').Pool(NCO, initializer=pfw.init_worker, initargs=(ib,)) as pl:
        for j, o in enumerate(pl.imap(cand, list(enumerate(rc)), chunksize=16)):
            if o is not None: Q[j], Wm[j], V[j], res[j], r8[j] = o
    good = res < RES; out.update(rejected=int((~good).sum()), failed=int(np.isinf(res).sum()), res_q=np.quantile(res[np.isfinite(res)], [.5, .99, .999]).tolist(), r8_q=np.quantile(r8, [.5, .99]).tolist()); log('candidates', NC, 'rejected', (~good).sum(), 'node residual q50/99/99.9', np.array(out['res_q'])); stage('waveforms')
    rc, Q, Wm, V = rc[good], Q[good], Wm[good], V[good]; n = len(rc); L = lmc(rc); threadpool_limits(NTH)
    taus = np.arange(-3e-3, 3e-3 + 1e-9, 2.5e-4); S = np.stack([(B * np.exp(2j * np.pi * f * t)[None]) @ B.conj().T for t in taus]); cpl = pmsl.ext_coeffs(fw.draw_extrinsic(256, np.random.default_rng(17)))
    V = V.reshape(n * NREP, K); cov = np.zeros(n * NREP, bool); lib = []; DL = []; order = np.random.default_rng(23).permutation(n); tl = time.time(); NT = len(taus)
    for m, i in enumerate(order):
        if cov[i * NREP:(i + 1) * NREP].all(): continue
        lib.append(i); a, b = (np.searchsorted(L, L[i] - WIN), np.searchsorted(L, L[i] + WIN)) if WIN else (0, n); s0 = a * NREP; u = s0 + np.nonzero(~cov[s0:b * NREP])[0]
        u = u[(np.abs(V[u] @ Q[i].conj().T) ** 2).sum(1) > PRE ** 2]; A = np.einsum('tkl,ml->ktm', S, Q[i].conj(), optimize=True).reshape(K, -1).astype(np.complex64); Wn = wnorm(Wm[i], cpl)
        for c0 in range(0, len(u), 8000):
            uu = u[c0:c0 + 8000]; y = (V[uu] @ A).reshape(len(uu), NT, R); g, t = np.nonzero((np.abs(y) ** 2).sum(2) >= THETA ** 2)
            if len(g): h = np.unique(uu[g[np.abs(y[g, t] @ Wn).max(1) >= THETA]]); cov[h] = True; DL.append(np.abs(L[h // NREP] - L[i]))
        if len(lib) % 2000 == 0: log('placed', len(lib), 'after', m + 1, 'of', n)
    lib = np.array(lib); out.update(J=len(lib), dlnmc_q=np.quantile(np.concatenate(DL), [.5, .9, .99, .999, 1]).tolist(), accept_last10=float(np.isin(order[-n // 10:], lib).mean())); log('LIBRARY', len(lib), '|dlnMc| covered q50/90/99/99.9/max', np.round(out['dlnmc_q'], 4), 'accepted in last 10%', round(out['accept_last10'], 3)); stage('placement')
    np.savez(f'{P}/fastbank/cache/lib_{NAME}.npz', rows=rc[lib], Q=Q[lib], W=Wm[lib].astype(np.complex64), B=B.astype(np.complex64), f=f); QL, WL = shm((len(lib), R, K), np.complex64), shm((len(lib), 42, R), complex); QL[:], WL[:] = Q[lib], Wm[lib]; del Q, Wm, V
    cev = pmsl.ext_coeffs(fw.draw_extrinsic(2048, np.random.default_rng(18)))
    threadpool_limits(1)
    with mp.get_context('fork').Pool(NCO) as pl: e = np.array(pl.map(ev, range(NTE), chunksize=4))
    for nm, x in (('free', e[:, 0]), ('phys', e[:, 1])): out[nm] = dict(median=float(np.median(x)), q01=float(np.quantile(x, .01)), q01w=wq(x, w3), vol=float((x ** 3 * w3).sum() / w3.sum()))
    np.savez(f'{P}/fastbank/results/f5_{NAME}_eff.npz', free=e[:, 0], phys=e[:, 1], sigma=sg, rows=rt); stage('check'); log('phys', out['phys'], 'free', out['free']); log('done', out['cpu'])
