"""F6: densify a finished f5 tile. Adds NNEW fresh candidates (independent seed) to library lib_<NAME>: the old points are kept and mark what they
cover, then new candidates are placed greedily as in f5. Coefficients of new candidates are taken in the saved basis (Bnew Bsaved^H rotation of the node fit).
Usage: WIN=.. python f6_add.py NAME NNEW SEED OUTNAME ; same env as f5 (NCORES NTH NTR NTE). Writes cache/lib_<OUTNAME>.npz, results/f5_<OUTNAME>.json"""
import sys, json, time
NAME, NNEW, SEED, OUT = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]; P = '@RUNS@'
o0 = json.load(open(f'{P}/fastbank/results/f5_{NAME}.json')); sys.argv = ['f5', str(o0['ib']), str(o0['mc'][0]), str(o0['mc'][1]), str(NNEW), OUT]
import f5_tile as T, numpy as np, scipy.linalg as sl, multiprocessing as mp; from threadpoolctl import threadpool_limits
fw, pfw, pmsl, log, R, NREP = T.fw, T.pfw, T.pmsl, T.log, T.R, T.NREP; assert T.WIN > 0 and OUT != NAME
z = np.load(f'{P}/fastbank/cache/lib_{NAME}.npz'); Bs, Q0, W0, r0, f = z['B'].astype(complex), z['Q'], z['W'].astype(complex), z['rows'], z['f']; K = len(Bs); J0 = len(r0)
Wt, sg, rt = T.gen('test', T.NTE, 42); W, _, _ = T.gen('train', T.NTR, 41); pfw.init_worker(T.ib); threadpool_limits(T.NTH); wt = pfw._G['wt']; w3 = np.where(sg < 5 * np.median(sg), sg ** 3, 0); T.out['loud_outliers'] = int((w3 == 0).sum()); NB = o0['NB']
B, _ = fw.svd_basis(W, min(1200, T.NTR // 3)); del W; B = B[:NB].astype(complex); G = B @ Bs.conj().T; log('basis', B.shape, 'saved-basis norm captured (min)', (np.abs(G) ** 2).sum(0).min().round(6))
piv = sl.qr(B, mode='r', pivoting=True)[1][:NB]; nd = np.unique(np.r_[piv, np.interp(np.linspace(0, 1, NB // 2), np.linspace(0, 1, NB), np.sort(piv)).round().astype(int)])
T.BN = B[:, nd].copy(); T.PI = np.linalg.pinv(T.BN.T); T.FN, T.WN = f[nd].copy(), wt[nd].copy(); T.K = K; T.ROT = G; T.out.update(K=K, NB=NB, nodes=len(nd), base=NAME, J0=J0, ncand_total=o0.get('ncand_total', o0['ncand']) + NNEW); del B
T.NTAU = len(tt := np.arange(-5e-3, 5e-3 + 1e-9, 2.5e-4)); T.Cs = np.stack([(Wt * np.exp(2j * np.pi * f * t)[None].astype(np.complex64)) @ Bs.conj().T.astype(np.complex64) for t in tt]); del Wt; T.stage('basis')
rc, _ = T.rows('train', NNEW, SEED); rc = rc[np.argsort(T.lmc(rc))]; Q = T.shm((NNEW, R, K), np.complex64); Wm = T.shm((NNEW, 42, R), complex); V = T.shm((NNEW, NREP, K), np.complex64); res = np.full(NNEW, np.inf)
with mp.get_context('fork').Pool(T.NCO, initializer=pfw.init_worker, initargs=(T.ib,)) as pl:
    for j, o in enumerate(pl.imap(T.cand, list(enumerate(rc)), chunksize=16)):
        if o is not None: Q[j], Wm[j], V[j], res[j] = o[:4]
g = res < T.RES; T.out.update(rejected=int((~g).sum())); log('candidates', NNEW, 'rejected', (~g).sum(), 'res', np.quantile(res[np.isfinite(res)], [.5, .99, .999])); T.stage('waveforms')
rc, Q, Wm, V = rc[g], Q[g], Wm[g], V[g]; n = len(rc); L = T.lmc(rc); L0 = T.lmc(r0); threadpool_limits(T.NTH); taus = np.arange(-3e-3, 3e-3 + 1e-9, 2.5e-4); NT = len(taus)
S = np.stack([(Bs * np.exp(2j * np.pi * f * t)[None]) @ Bs.conj().T for t in taus]); cpl = pmsl.ext_coeffs(fw.draw_extrinsic(256, np.random.default_rng(17))); V = V.reshape(n * NREP, K); cov = np.zeros(n * NREP, bool)
def mark(q, wm, l):
    a, b = np.searchsorted(L, [l - T.WIN, l + T.WIN]) * NREP; u = a + np.nonzero(~cov[a:b])[0]
    u = u[(np.abs(V[u] @ q.conj().T) ** 2).sum(1) > T.PRE ** 2]; A = np.einsum('tkl,ml->ktm', S, q.conj(), optimize=True).reshape(K, -1).astype(np.complex64); Wn = T.wnorm(wm, cpl)
    for c0 in range(0, len(u), 8000):
        uu = u[c0:c0 + 8000]; y = (V[uu] @ A).reshape(len(uu), NT, R); gg, t = np.nonzero((np.abs(y) ** 2).sum(2) >= T.THETA ** 2)
        if len(gg): cov[np.unique(uu[gg[np.abs(y[gg, t] @ Wn).max(1) >= T.THETA]])] = True
for j in range(J0): mark(Q0[j], W0[j], L0[j])
fc = cov.reshape(n, NREP).all(1).mean(); T.out.update(new_covered_by_old=float(fc)); log('old library covers', round(fc, 3), 'of new candidates'); lib = []; order = np.random.default_rng(23).permutation(n)
for i in order:
    if not cov[i * NREP:(i + 1) * NREP].all(): lib.append(i); mark(Q[i], Wm[i], L[i])
lib = np.array(lib); J = J0 + len(lib); T.out.update(J=J, accept_last10=float(np.isin(order[-n // 10:], lib).mean())); log('LIBRARY', J, 'added', len(lib), 'accepted in last 10%', round(T.out['accept_last10'], 3)); T.stage('placement')
T.QL, T.WL = T.shm((J, R, K), np.complex64), T.shm((J, 42, R), complex); T.QL[:J0], T.QL[J0:], T.WL[:J0], T.WL[J0:] = Q0, Q[lib], W0, Wm[lib]
np.savez(f'{P}/fastbank/cache/lib_{OUT}.npz', rows=np.r_[r0, rc[lib]], Q=T.QL, W=T.WL.astype(np.complex64), B=z['B'], f=f); del Q, Wm, V
T.cev = pmsl.ext_coeffs(fw.draw_extrinsic(2048, np.random.default_rng(18))); threadpool_limits(1)
with mp.get_context('fork').Pool(T.NCO) as pl: e = np.array(pl.map(T.ev, range(T.NTE), chunksize=4))
for nm, x in (('free', e[:, 0]), ('phys', e[:, 1])): T.out[nm] = dict(median=float(np.median(x)), q01=float(np.quantile(x, .01)), q01w=T.wq(x, w3), vol=float((x ** 3 * w3).sum() / w3.sum()))
np.savez(f'{P}/fastbank/results/f5_{OUT}_eff.npz', free=e[:, 0], phys=e[:, 1], sigma=sg, rows=rt); T.stage('check'); log('phys', T.out['phys'], 'free', T.out['free']); log('done', T.out['cpu'])
