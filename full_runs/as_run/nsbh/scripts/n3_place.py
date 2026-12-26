"""N3: stochastic placement of the NSBH mode-subspace library (exact orientation dependence, as precessing/p2_place2),
match(v, j) = max_t max_e |<S_t v, s_je>| / ||s_je||, and its effectualness on the n1 test set of the same kind.
Speed-up for large K: a representative is checked at all shifts only if its free rank-r projection on point j at zero
shift exceeds PRE (default 0.5); this can only miss coverage, i.e. over-place (J is conservative).
Usage: FLOW=.. MCW=.. python n3_place.py KIND NP K r thetas"""
import os, sys, json, time
import numpy as np
sys.path.insert(0, '@RUNS@/precessing/scripts')
import pmsl  # noqa: E402
import nfw  # noqa: E402
fw = nfw.fw
KIND, NP, K, r = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
THETAS = [float(x) for x in sys.argv[5].split(',')]
PRE = float(os.environ.get('PRE', 0.5)); NREP, NE_PL, NE_EV = 8, 256, 2048
T0 = time.time()
def log(*a):
    print(f'[{time.time()-T0:7.0f}s]', *a, flush=True)
PSUF = f'{nfw.tag()}_{KIND}_n{NP}_K{K}_no48'
z = np.load(f'{nfw.NPROJ}/cache/pool_{PSUF}.npz')
M = pmsl.modes_from_pool(z['C'], z['iota'], z['phi']); n = len(M)
Q, W, resid = pmsl.compress(M, r)
log('pool', n, 'per-point resid at r: median', np.median(resid), 'q99', np.quantile(resid, 0.99))
B = np.load(f'{nfw.NPROJ}/cache/basis_{nfw.tag()}_{KIND}_n8000_k3000.npz')['B'][:K]
taus = np.arange(-3e-3, 3e-3 + 1e-9, 2.5e-4); NT = len(taus)
S = np.stack([(B * np.exp(2j * np.pi * nfw.F * t)[None]) @ B.conj().T for t in taus])
rng = np.random.default_rng(17)
cpl = pmsl.ext_coeffs(fw.draw_extrinsic(NE_PL, rng)); cev = pmsl.ext_coeffs(fw.draw_extrinsic(NE_EV, rng))
crep = pmsl.ext_coeffs(fw.draw_extrinsic(n * NREP, rng)).reshape(n, NREP, 42)
V = np.einsum('nei,nik->nek', crep, M).reshape(n * NREP, K); del M
V /= np.linalg.norm(V, axis=1, keepdims=True); V = V.astype(np.complex64)
Q64 = Q.astype(np.complex64)


def wnorm(j, c):
    w = c @ W[j]
    return (w / np.linalg.norm(w, axis=1, keepdims=True)).conj().T


def cover_update(i, cov, theta):
    unc = np.nonzero(cov < theta)[0]
    if len(unc) == 0:
        return
    f0 = np.sqrt((np.abs(V[unc] @ Q64[i].conj().T) ** 2).sum(axis=1))
    u = unc[f0 > PRE]
    if len(u) == 0:
        return
    A = np.einsum('tkl,ml->ktm', S, Q[i].conj()).reshape(K, -1).astype(np.complex64)
    Wn = wnorm(i, cpl)
    for s0 in range(0, len(u), 4000):
        uu = u[s0:s0 + 4000]
        Y = (V[uu] @ A).reshape(len(uu), NT, r)
        fr = np.sqrt((np.abs(Y) ** 2).sum(axis=2).max(axis=1))
        need = fr > cov[uu]
        if need.any():
            ph = np.abs(Y[need].reshape(-1, r) @ Wn).reshape(need.sum(), NT, -1).max(axis=(1, 2))
            cov[uu[need]] = np.maximum(cov[uu[need]], ph)


H, sh, _, _ = nfw.cached_signals('test', 2000, 22, KIND)
taus_t = np.arange(-5e-3, 5e-3 + 1e-9, 2.5e-4)
Ct0 = (H @ B.conj().T).astype(np.complex64)
Cs = np.stack([c for _, c in fw.shifted_coeffs(H, B, nfw.F, taus_t)]).astype(np.complex64); del H   # NT x n x K
w3 = sh ** 3


def effectualness(lib):
    """free/phys max over library points and shifts; candidates (test, point) pre-selected by zero-shift free > PRE."""
    QL = Q64[lib]; nl = len(lib)
    f0 = np.zeros((len(Ct0), nl), np.float32)
    for c0 in range(0, nl, 2000):
        Y = np.einsum('nk,jrk->njr', Ct0, QL[c0:c0 + 2000].conj())
        f0[:, c0:c0 + 2000] = np.sqrt((np.abs(Y) ** 2).sum(axis=2))
    free, phys = np.zeros(len(Ct0)), np.zeros(len(Ct0))
    Wn = {}
    for i in range(len(Ct0)):
        cand = np.nonzero(f0[i] > min(PRE, f0[i].max() * 0.8))[0]
        Y = np.einsum('tk,jrk->tjr', Cs[:, i], QL[cand].conj())          # NT x nc x r
        fr2 = (np.abs(Y) ** 2).sum(axis=2); free[i] = np.sqrt(fr2.max())
        order = np.argsort(-fr2.ravel()); best = 0.
        for o in order:
            if fr2.ravel()[o] <= best ** 2:
                break
            t, jj = divmod(o, len(cand)); j = lib[cand[jj]]
            if j not in Wn:
                Wn[j] = wnorm(j, cev)
            best = max(best, np.abs(Y[t, jj] @ Wn[j]).max())
        phys[i] = best
    return free, phys


def summ(e):
    return dict(median=float(np.median(e)), q01=float(np.quantile(e, 0.01)), q01_w=float(fw.weighted_quantile(e, 0.01, w3)),
                frac95=float(np.mean(e >= 0.95)))


res = {'kind': KIND, 'K': K, 'r': r, 'n_pool': n, 'PRE': PRE, 'resid_median': float(np.median(resid)),
       'resid_q99': float(np.quantile(resid, 0.99))}
order = np.random.default_rng(23).permutation(n)
for theta in THETAS:
    cov = np.zeros(len(V)); lib = []; nseen = []
    for k_, i in enumerate(order):
        if cov[i * NREP:(i + 1) * NREP].min() >= theta:
            continue
        lib.append(i); cover_update(i, cov, theta)
        if len(lib) % 500 == 0:
            log(f'theta {theta}: placed {len(lib)} after {k_ + 1} candidates')
        nseen.append((k_ + 1, len(lib)))
    lib = np.array(lib)
    fr, ph = effectualness(lib)
    res[f'theta{theta}'] = dict(n_lib=int(len(lib)), free=summ(fr), phys=summ(ph),
                                growth=nseen[::max(1, len(nseen) // 50)])
    np.save(f'{nfw.NPROJ}/results/n3_lib_{PSUF}_r{r}_theta{theta}.npy', lib)
    R = res[f'theta{theta}']
    log(f'theta={theta}: J={len(lib)} phys med {R["phys"]["median"]:.3f} q01 {R["phys"]["q01"]:.3f} q01w {R["phys"]["q01_w"]:.3f}'
        f' | free q01 {R["free"]["q01"]:.3f}')
    json.dump(res, open(f'{nfw.NPROJ}/results/n3_place_{PSUF}_r{r}.json', 'w'), indent=1)
log('done')
