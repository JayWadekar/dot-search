"""T6: mean-anomaly-marginalized library placement for TEOB-Dali eccentric + precessing + HM (TP) signals at BBH_2 (POP=1), as
nsbh/scripts/ne13_zmarg.py 'place' (sign continuity, Fourier interpolation NZ -> ZI anomalies, joint rank-r subspace per point,
representatives at a random grid anomaly and orientation, physical coverage over orientations x grid at theta) on tew.zpool files.
Effectualness on the TP test signals (seeds SIG, default 23): free (rank-r) and physical (2048 orientations x grid), +-5 ms.
Usage: POP=1 [ZI=8] python t6_place.py r theta NC1,NC2,.. NZ S1,S2,.. [NCUSE]   (K env, default 150)"""
import os, sys, json, time
import numpy as np
T0 = time.time()
def log(*a):
    print(f'[{time.time()-T0:7.0f}s]', *a, flush=True)
MODE = 'place'; ARGS = sys.argv[1:]
sys.path.insert(0, '@RUNS@/precessing/scripts')
import pmsl  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tew  # noqa: E402
fw = tew.fw; fw._init_worker(2, 0)

if int(os.environ.get('NBLAS', 1)) > 1:   # fw._init_worker sets threadpool_limits(1) (fork workers); restore BLAS threads in the main process
    from threadpoolctl import threadpool_limits; threadpool_limits(int(os.environ['NBLAS']))
r, theta, NZ = int(ARGS[0]), float(ARGS[1]), int(ARGS[3]); NZ0 = NZ
NCL, SDL = [int(x) for x in ARGS[2].split(',')], ARGS[4].split(','); SEED = '-'.join(SDL)   # several zpools: NC and SEED comma lists
NCUSE = int(ARGS[5]) if len(ARGS) > 5 else sum(NCL); tew_K = int(os.environ.get('ZK', 150))
K = int(os.environ.get('K', 150)); PRE = float(os.environ.get('PRE', 0.5))
SIG = [x for x in os.environ.get('SIG', '23').split(',') if x]; NREP, NE_PL, NE_EV = 8, 256, int(os.environ.get('NEV', 2048))   # NEV: orientation draws of the physical evaluation fit
TAG = 'BBH_2_TP_pop_e0.4_f10' + tew.GS
ZI = int(os.environ.get('ZI', 0))
Ms, prow, left = [], [], NCUSE   # load zpools one at a time, only the first NCUSE candidates, kept complex64 (memory)
MA = os.environ.get('MA', '')   # 1: load the pre-aligned pool from t6a_align.py (cache/zpoolA_*), skip align_chain here
if MA:
    _fa = [x for x in __import__('glob').glob(f'{tew.EPROJ}/cache/zpoolA_{TAG}{tew.QS}_z{NZ}_K{K}_s{SEED}_nc*.npy') if not x.endswith(('_rows.npy', '_par.npy'))][0]
    _mm = np.load(_fa, mmap_mode='r'); NOUT = min(NCUSE, len(_mm))
    EVALONLY = os.environ.get('EVALONLY', '')   # 1: evaluate a saved placement (<out>_lib.npz) loading only the library rows (low memory)
    if EVALONLY:
        _lf = f'{tew.EPROJ}/results/t6_place_{TAG}_K{K}_r{r}_th{theta}_z{NZ}_s{SEED}_nc{NOUT}_lib.npz'; _z = np.load(_lf)
        LIBSEL, GROWTH = _z['lib'], [tuple(x) for x in _z['growth']]
        Ms = [np.array(_mm[np.sort(LIBSEL)])[np.argsort(np.argsort(LIBSEL))]]; prow = [np.load(_fa[:-4] + '_rows.npy')[LIBSEL]]
        log('evaluation only: library', len(LIBSEL), 'from', _lf)
    else:
        Ms = [np.array(_mm[:NCUSE])]; prow = [np.load(_fa[:-4] + '_rows.npy')[:NCUSE]]
    NCL = []; log('pre-aligned pool', _fa)
else:
    EVALONLY = ''
for nc_, sd_ in zip(NCL, SDL):
    if left <= 0:
        break
    q = np.load(f'{tew.EPROJ}/cache/zpool_{TAG}_nc{nc_}_z{NZ}_K{tew_K}_s{sd_}.npz'); m_ = q['M']
    Ms.append(np.ascontiguousarray(m_[:left, ..., :K])); prow.append(q['rows'][:left]); left -= len(Ms[-1]); del m_, q
M = np.concatenate(Ms) if len(Ms) > 1 else Ms[0]; prow = np.concatenate(prow); n = len(M); del Ms
BASE = os.environ.get('BASE', ''); JB = 0   # incremental: BASE = prefix of a saved placement (<BASE>_lib.npz indexes BASEPOOL, a zpoolA
if BASE:                                   # file); its points enter the library first, then the new pool's candidates are placed at theta
    _zb = np.load(BASE + '_lib.npz')['lib']; _bp = os.environ['BASEPOOL']; _mb = np.load(_bp, mmap_mode='r')
    MB = np.array(_mb[np.sort(_zb)])[np.argsort(np.argsort(_zb))]; JB = len(MB)
    M = np.concatenate([MB, M]); prow = np.concatenate([np.load(_bp[:-4] + '_rows.npy')[_zb], prow]); n = len(M); del MB, _mb
    log('base library', JB, 'from', BASE)
if not EVALONLY:
    NOUT = n
log('loaded', n, 'candidates', M.shape, M.dtype)
# sign continuity in zeta: ne2.modes fixes arg h22(peak) = 0 per anomaly, so the orbital phase is defined mod pi and the odd-m
# modes can flip sign between anomalies (harmless on a grid, = phi_ref + pi; breaks the Fourier interpolation)
if not MA:
    _Bal = np.load(f'{tew.EPROJ}/cache/basis_{TAG}_n8000_s12_k400.npz')['B']
    M, _par = tew.align_chain(M, _Bal, fw._G['f']); del _Bal
    log('continuity alignment (time + rotation) along the anomaly grid; |dt| median ms', float(1e3 * np.median(np.abs(_par[:, 1:, 0]))))
if ZI:   # Fourier interpolation (|k| <= (NZ - 1) / 2) from the NZ generated anomalies to a grid of ZI anomalies
    km = NZ // 2; ks = np.arange(-km, km + 1); zg = 2 * np.pi * np.arange(NZ) / NZ; zi = 2 * np.pi * np.arange(ZI) / ZI   # even NZ: Nyquist split +-km (pinv, min norm)
    Ai = (np.exp(1j * np.outer(zi, ks)) @ np.linalg.pinv(np.exp(1j * np.outer(zg, ks)))).astype(np.complex64)
    M = np.einsum('zs,nsik->nzik', Ai, M); NZ = ZI; log('interpolated to', ZI, 'anomalies (kmax', km, ')')
M = M.astype(np.complex64)
Q = np.zeros((n, r, K), np.complex64); W = np.zeros((n, NZ * 42, r), np.complex64); resid = np.zeros(n)
for c0 in range(0, n, 200):
    q_, w_, re_ = pmsl.compress(M[c0:c0 + 200].reshape(-1, NZ * 42, K).astype(np.complex128), r)
    Q[c0:c0 + 200] = q_; W[c0:c0 + 200] = w_; resid[c0:c0 + 200] = re_
log('pool', n, 'x', NZ, f'joint per-point resid at r {r}: median', float(np.median(resid)), 'q99', float(np.quantile(resid, 0.99)))
B = np.load(f'{tew.EPROJ}/cache/basis_{TAG}_n8000_s12_k400.npz')['B'][:K].astype(np.complex128)
taus = np.arange(-3e-3, 3e-3 + 1e-9, 2.5e-4); NT = len(taus); FB = fw._G['f']
S = np.stack([(B * np.exp(2j * np.pi * FB * t)[None]) @ B.conj().T for t in taus])
rng = np.random.default_rng(17)
cpl = pmsl.ext_coeffs(fw.draw_extrinsic(NE_PL, rng)); cev = pmsl.ext_coeffs(fw.draw_extrinsic(NE_EV, rng))
# representatives: NREP per candidate, each at a random grid anomaly and a random orientation
V = np.zeros((0 if EVALONLY else n * NREP, K), np.complex64)
for c0 in range(0, 0 if EVALONLY else n, 500):
    m_ = min(500, n - c0); cr = pmsl.ext_coeffs(fw.draw_extrinsic(m_ * NREP, rng)).reshape(m_, NREP, 42)
    g = rng.integers(0, NZ, (m_, NREP)); Mg = M[c0 + np.arange(m_)[:, None], g]            # (m_, NREP, 42, K)
    V[c0 * NREP:(c0 + m_) * NREP] = np.einsum('nei,neik->nek', cr, Mg).reshape(-1, K)
del M
V /= np.linalg.norm(V, axis=1, keepdims=True)


def wnorm(j, c):
    w = np.einsum('ei,zir->zer', c, W[j].reshape(NZ, 42, r)).reshape(-1, r)
    return (w / np.linalg.norm(w, axis=1, keepdims=True)).conj().T


LO = [0]   # FASTBASE: first rep index tracked (BASE: only the new candidates' reps matter for placement)


def cover_update(i, cov, u=None):
    if u is None:
        unc = np.nonzero(cov[LO[0]:] < theta)[0] + LO[0]
        if len(unc) == 0:
            return
        f0 = np.sqrt((np.abs(V[unc] @ Q[i].conj().T) ** 2).sum(axis=1)); u = unc[f0 > PRE]
    if len(u) == 0:
        return
    A = np.einsum('tkl,ml->ktm', S, Q[i].conj()).reshape(K, -1).astype(np.complex64); Wn = wnorm(i, cpl)
    for s0 in range(0, len(u), 4000):
        uu = u[s0:s0 + 4000]; Y = (V[uu] @ A).reshape(len(uu), NT, r)
        fr = np.sqrt((np.abs(Y) ** 2).sum(axis=2).max(axis=1)); need = fr > cov[uu]
        if need.any():
            ph = np.abs(Y[need].reshape(-1, r) @ Wn).reshape(need.sum(), NT, -1).max(axis=(1, 2))
            cov[uu[need]] = np.maximum(cov[uu[need]], ph)


out = f'{tew.EPROJ}/results/t6_place_{TAG}_K{K}_r{r}_th{theta}_z{NZ}' + (f'from{NZ0}' if ZI else '') + f'_s{SEED}{tew.QS}_nc{NOUT}' + (f'_base{JB}' if BASE else '')
order = np.random.default_rng(23).permutation(n); cov = np.zeros(len(V)); lib = []; growth = []
if BASE:
    lib = list(range(JB))
    if os.environ.get('FASTBASE', '1') == '1':   # blocked prefilter (GEMM over 64 base points) on the new reps only; same fine step
        LO[0] = JB * NREP
        for b0 in range(0, JB, 64):
            m_ = min(64, JB - b0); unc = np.nonzero(cov[LO[0]:] < theta)[0] + LO[0]
            if len(unc) == 0:
                break
            F = np.empty((len(unc), m_), np.float32); Qb = Q[b0:b0 + m_].reshape(m_ * r, K).conj().T
            for s0 in range(0, len(unc), 50000):
                F[s0:s0 + 50000] = np.sqrt((np.abs(V[unc[s0:s0 + 50000]] @ Qb) ** 2).reshape(-1, m_, r).sum(axis=2))
            for ii in range(m_):
                cover_update(b0 + ii, cov, unc[F[:, ii] > PRE])
            if b0 % 2560 == 0:
                log('base cover', b0 + m_, 'of', JB, 'new reps covered', float(np.mean(cov[LO[0]:] >= theta)))
    else:
        for i in lib:
            cover_update(i, cov)
    order = JB + np.random.default_rng(23).permutation(n - JB); log('base library covers', float(np.mean(cov[JB * NREP:] >= theta)), 'of the new reps')
if os.environ.get('RELIB') and os.path.exists(out + '_lib.npz'):   # reuse a saved placement (evaluation only)
    _z = np.load(out + '_lib.npz'); lib, growth = list(_z['lib']), [tuple(x) for x in _z['growth']]; order = []; log('reloaded library', len(lib))
if EVALONLY:   # rows of M / Q / W are the library points in library order
    order = []; lib, growth = list(range(n)), GROWTH
for k_, i in enumerate(order):
    if cov[i * NREP:(i + 1) * NREP].min() >= theta:
        continue
    lib.append(i); cover_update(i, cov); growth.append((k_ + 1, len(lib)))
    if len(lib) % 100 == 0:
        log(f'placed {len(lib)} after {k_ + 1} candidates')
lib = np.array(lib); J = len(lib); log('library J', J, 'of', n, 'candidates; reps covered', float(np.mean(cov >= theta)))
if not EVALONLY:
    np.savez(out + '_lib.npz', lib=lib, growth=np.array(growth))   # saved before the evaluation (an OOM there lost a 3 h placement)
del V
B64 = B.astype(np.complex64); BH64 = np.ascontiguousarray(B64.conj().T); taus_t = np.arange(-5e-3, 5e-3 + 1e-9, 2.5e-4); QL = Q[lib]; WN = {}
QLc = QL.conj(); del Q
WNCACHE = int(os.environ.get('WNCACHE', 1))   # 0: do not cache the normalized orientation matrices (~1 MB per point)
PH_T = np.stack([np.exp(2j * np.pi * FB * t) for t in taus_t]).astype(np.complex64)


def evaluate(X, name):   # as ne3: free (rank-r) and physical (orientations x grid) fit, max over +-5 ms
    free, phys = np.zeros(len(X)), np.zeros(len(X))
    for c0 in range(0, len(X), 200):
        Xc = X[c0:c0 + 200].astype(np.complex64)
        Cs = np.stack([(Xc * PH_T[t][None]) @ BH64 for t in range(len(taus_t))])
        for ii in range(len(Xc)):
            i = c0 + ii
            f0 = np.sqrt((np.abs(QLc @ Cs[len(taus_t) // 2, ii]) ** 2).sum(axis=1))
            cand = np.nonzero(f0 > min(PRE, f0.max() * 0.8))[0]
            Y = np.einsum('tk,jrk->tjr', Cs[:, ii], QLc[cand]); fr2 = (np.abs(Y) ** 2).sum(axis=2); free[i] = np.sqrt(fr2.max())
            best = 0.
            for o in np.argsort(-fr2.ravel()):
                if fr2.ravel()[o] <= best ** 2:
                    break
                t, jj = divmod(o, len(cand)); j = lib[cand[jj]]
                wn_ = WN.get(j)
                if wn_ is None:
                    wn_ = wnorm(j, cev)
                    if WNCACHE:
                        WN[j] = wn_
                best = max(best, float(np.abs(Y[t, jj] @ wn_).max()))
            phys[i] = best
            if i % 500 == 0:
                log(name, i, 'phys', round(best, 3), 'free', round(free[i], 3))
    return free, phys


def wq(x, ww, q=0.01):
    o = np.argsort(x); c = np.cumsum(ww[o]) / ww.sum(); return float(x[o][np.searchsorted(c, q)])


Xs, ss, rs = [], [], []
for sd in SIG:
    zs = np.load(f'{tew.EPROJ}/cache/sig_BBH_2_test_TP_pop_e0.4_f10{tew.GS}_n2000_s{sd}.npz'); Xs.append(zs['W']); ss.append(zs['sigma']); rs.append(zs['rows'])
Xs = np.concatenate(Xs); ss = np.concatenate(ss); rs = np.concatenate(rs)
PART = os.environ.get('PART', '')   # 'a:b': evaluate only signals a..b-1 (chunks on several hosts), save <out>_part{a}-{b}_sig.npz and stop
if PART:
    a_, b_ = [int(x) for x in PART.split(':')]; Xs, ss, rs = Xs[a_:b_], ss[a_:b_], rs[a_:b_]
    fs, ps = evaluate(Xs, 'sig'); np.savez(out + f'_part{a_}-{b_}_sig.npz', phys=ps, free=fs, sigma=ss, rows=rs); log('done part', out, PART); sys.exit()
SIGIDX = os.environ.get('SIGIDX', '')   # path to a .npy of signal indices (e.g. the tail): evaluate only those, save <out>_nev{NEV}_idx<name>_sig.npz
if SIGIDX:
    ix = np.load(SIGIDX); Xs, ss, rs = Xs[ix], ss[ix], rs[ix]; nm_ = os.path.basename(SIGIDX)[:-4]
    fs, ps = evaluate(Xs, 'sig'); np.savez(out + f'_nev{NE_EV}_idx{nm_}_sig.npz', phys=ps, free=fs, sigma=ss, rows=rs, idx=ix); log('done idx', out, nm_); sys.exit()
fs, ps = evaluate(Xs, 'sig'); del Xs; ws = ss ** 3; rg_ = np.random.default_rng(0)
res = dict(tag=TAG, commit=tew.COMMIT, r=r, theta=theta, K=K, NZ=NZ, NZ0=NZ0, n_cand=NOUT, waveforms=NOUT * NZ0, J=J, resid_median=float(np.median(resid)),
           growth=growth[::max(1, len(growth) // 60)], sig={})
for nm, m in [('all', rs[:, 8] >= 0), ('e<0.1', rs[:, 8] < 0.1), ('e>0.3', rs[:, 8] >= 0.3)]:
    ii = np.nonzero(m)[0]; bt = [wq(ps[b_], ws[b_]) for b_ in rg_.choice(ii, (300, len(ii)))]
    res['sig'][nm] = dict(n=len(ii), lib_q01_w=wq(ps[m], ws[m]), lib_q01_w_std=float(np.std(bt)), lib_q05_w=wq(ps[m], ws[m], 0.05),
                          lib_median=float(np.median(ps[m])), free_q01_w=wq(fs[m], ws[m]), lib_ff3_w=float((ws[m] * ps[m] ** 3).sum() / ws[m].sum()))
    log('sig', nm, res['sig'][nm])
np.savez(out + '_sig.npz', phys=ps, free=fs, sigma=ss, rows=rs)
json.dump(res, open(out + '.json', 'w'), indent=1); np.savez(out + '.npz', lib=LIBSEL if EVALONLY else lib)
log('done', out)
