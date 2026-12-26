"""P2 (exact orientations): stochastic placement of the precessing mode-subspace library with PHYSICAL coverage
  match(v, j) = max_t max_e |<S_t v, s_je>| / ||s_je||,  s_je = c(e) M_j  (exact orientation dependence, pmsl)
and effectualness of the placed library on the held-out test signals:
  phys : same with a dense extrinsic set (n_e_eval draws; lower bound on the continuous max)
  free : max_t ||Q_j^(r) S_t c||  (upper bound; analogous to production's free 3-filter projection)
Usage: python p2_place2.py TAG(P|Z|A) K r thetas [pool_file_suffix]"""
import os as _os
IB = int(_os.environ.get('IB', 7)); BS = '' if IB == 7 else f'_BBH{IB}'
import sys, json, time
import numpy as np
sys.path.insert(0, '@RUNS@/precessing/scripts')
import pfw, pmsl
FB = '@RUNS@/fastbank'; WIN = float(_os.environ.get('WIN', 0)); NBLAS = int(_os.environ.get('NBLAS', 8))
fw = pfw.fw
tag = sys.argv[1]; K = int(sys.argv[2]); r = int(sys.argv[3])
THETAS = [float(x) for x in sys.argv[4].split(',')]
PSUF = sys.argv[5] if len(sys.argv) > 5 else 'n6000_K100_no48'
NREP, NE_PL, NE_EV = 8, 256, 2048
T0 = time.time()
def log(*a):
    print(f'[{time.time()-T0:7.0f}s]', *a, flush=True)
z = np.load(f'{FB}/cache/pool_BBH_{IB}_{tag}_{PSUF}.npz')
NUSE = int(_os.environ.get('NUSE', 0)) or len(z['C'])
M = pmsl.modes_from_pool(z['C'][:NUSE, :, :K], z['iota'], z['phi']); n = len(M)
Q, W, resid = pmsl.compress(M, r)
log('pool', n, 'per-point resid at r: median', np.median(resid), 'q99', np.quantile(resid, 0.99))
BASISF = _os.environ.get('BASISF', '')   # optional basis file (e.g. q20 low-q patch); default: the region's cached basis
B = np.load(BASISF)['B'] if BASISF else pfw.cached_basis(IB, 8000, 12, 800, True)[0]; BK = B[:K]
fw._init_worker(IB, 0); f = fw._G['f']
from threadpoolctl import threadpool_limits; threadpool_limits(NBLAS)
taus = np.arange(-3e-3, 3e-3 + 1e-9, 2.5e-4); NT = len(taus)
S = np.stack([(BK * np.exp(2j * np.pi * f * t)[None]) @ BK.conj().T for t in taus])
rng = np.random.default_rng(17)
cpl = pmsl.ext_coeffs(fw.draw_extrinsic(NE_PL, rng)); cev = pmsl.ext_coeffs(fw.draw_extrinsic(NE_EV, rng))
# representatives: exact physical signals at random extrinsic draws
crep = pmsl.ext_coeffs(fw.draw_extrinsic(n * NREP, rng)).reshape(n, NREP, 42)
V = np.einsum('nei,nik->nek', crep, M).reshape(n * NREP, K)
V /= np.linalg.norm(V, axis=1, keepdims=True)

def wnorm(j, c):
    w = c @ W[j]                                           # n_e x r
    return (w / np.linalg.norm(w, axis=1, keepdims=True)).conj().T   # r x n_e

_r = z['rows'][:n]; LMC = np.log((_r[:, 0] * _r[:, 1]) ** .6 / (_r[:, 0] + _r[:, 1]) ** .2); LMR = np.repeat(LMC, NREP); DL = []; NPAIR = [0]
def cover_update(i, cov, theta):
    unc = np.nonzero((cov < theta) & (np.abs(LMR - LMC[i]) < WIN))[0] if WIN else np.nonzero(cov < theta)[0]
    NPAIR[0] += len(unc)
    if len(unc) == 0:
        return
    A = np.einsum('tkl,ml->ktm', S, Q[i].conj()).reshape(K, -1)       # K x (NT r)
    Wn = wnorm(i, cpl)
    for s0 in range(0, len(unc), 4000):
        u = unc[s0:s0 + 4000]
        Y = (V[u] @ A).reshape(len(u), NT, r)
        fr = np.sqrt((np.abs(Y) ** 2).sum(axis=2).max(axis=1))        # free bound
        need = fr > cov[u]
        if need.any():
            Yn = Y[need].reshape(-1, r)
            ph = np.abs(Yn @ Wn).reshape(need.sum(), NT, -1).max(axis=(1, 2))
            cov[u[need]] = np.maximum(cov[u[need]], ph)
            DL.append(np.abs(LMR[u[need]] - LMC[i])[ph >= theta])

tests = {'P': (4000, 22, True), 'Z': (4000, 22, 'Z'), 'A': (2000, 23, False)}[tag]
TESTF = _os.environ.get('TESTF', '')     # optional test-signal file (W, sigma), first NTEST signals
if TESTF:
    _zt = np.load(TESTF); _nt = int(_os.environ.get('NTEST', 2000)); H, sh = _zt['W'][:_nt], _zt['sigma'][:_nt]
else:
    H, sh, rh, eh = pfw.cached_signals(IB, 'test', *tests)
# test signals and library share the linear-free time convention: search around 0 (NOT coarse_taus on the basis,
# whose power is ~time-invariant and gave bases off by 10-25 ms)
taus_t = np.arange(-5e-3, 5e-3 + 1e-9, 2.5e-4)
Cs = np.stack([c for _, c in fw.shifted_coeffs(H, BK, f, taus_t)]).astype(np.complex128)   # NT x n_test x K
w3 = sh ** 3
log('test stack', Cs.shape)

def effectualness(lib, chunk=100):
    free, phys = np.zeros(len(H)), np.zeros(len(H))
    Wn = np.stack([wnorm(j, cev) for j in lib])                         # nl x r x n_e
    for c0 in range(0, len(H), chunk):
        sl = slice(c0, min(c0 + chunk, len(H)))
        free[sl], phys[sl] = _eff_chunk(lib, Cs[:, sl], Wn)
    return free, phys

def _eff_chunk(lib, Cs, Wn):
    nl = len(lib)
    Yall = np.einsum('tnk,jrk->ntjr', Cs, Q[lib].conj())                # n x NT x nl x r
    free2 = (np.abs(Yall) ** 2).sum(axis=3)                             # n x NT x nl
    free = np.sqrt(free2.max(axis=(1, 2)))
    phys = np.zeros(Cs.shape[1])
    for i in range(Cs.shape[1]):
        fl = free2[i].ravel(); order = np.argsort(-fl)
        best = 0.
        for o in order:
            if fl[o] <= best ** 2:
                break
            t, jj = divmod(o, nl)
            best = max(best, np.abs(Yall[i, t, jj] @ Wn[jj]).max())
        phys[i] = best
    return free, phys

def summ(e):
    return dict(median=float(np.median(e)), q01=float(np.quantile(e, 0.01)), q01_w=float(fw.weighted_quantile(e, 0.01, w3)),
                q005=float(np.quantile(e, 0.005)), frac95=float(np.mean(e >= 0.95)))

res = {'tag': tag, 'K': K, 'r': r, 'n_pool': n, 'pool': PSUF}
if NUSE != len(z['C']): PSUF = f'{PSUF}_use{NUSE}'
order = np.random.default_rng(23).permutation(n)
# pool ceiling: all candidates (upper limit for any library from this pool) on the worst signals later
for theta in THETAS:
    cov = np.zeros(len(V)); lib = []
    for i in order:
        if cov[i * NREP:(i + 1) * NREP].min() >= theta:
            continue
        lib.append(i); cover_update(i, cov, theta)
    lib = np.array(lib)
    log('PLACED', len(lib), 'pairs', NPAIR[0], '|dlnMc| of covered reps q50/90/99/99.9/max', np.quantile(np.concatenate(DL), [.5, .9, .99, .999, 1]).round(4)); np.save(f'{FB}/results/lib_BBH{IB}_{PSUF}_win{WIN:g}.npy', lib)
    fr, ph = effectualness(lib)
    res[f'theta{theta}'] = dict(n_lib=int(len(lib)), sum_r=int(len(lib) * r), free=summ(fr), phys=summ(ph))
    np.save(f'{FB}/results/p2y_win{WIN:g}{BS}_lib_{tag}_{PSUF}_K{K}_r{r}_theta{theta}.npy', lib)
    np.savez(f'{FB}/results/p2y_win{WIN:g}{BS}_eff_{tag}_{PSUF}_K{K}_r{r}_theta{theta}.npz', free=fr, phys=ph)
    R = res[f'theta{theta}']
    log(f'theta={theta}: n_lib={len(lib)}  phys med {R["phys"]["median"]:.3f} q01 {R["phys"]["q01"]:.3f} q01w {R["phys"]["q01_w"]:.3f} '
        f'| free med {R["free"]["median"]:.3f} q01 {R["free"]["q01"]:.3f}')
    json.dump(res, open(f'{FB}/results/p2y_win{WIN:g}{BS}_place_{tag}_{PSUF}_K{K}_r{r}.json', 'w'), indent=1)
log('done')
