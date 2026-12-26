"""NE3: stochastic placement of an eccentric NSBH mode-subspace library (Mc 2.4 patch, e20 ~ U(0, E_MAX), mean anomaly
~ U(0, 2 pi) at 20 Hz) from the ne2 pools (cache/ecc_pool_*: mode coefficients M (n, 42, K) on the ne2 eccentric basis),
with exactly the n3 rule (NREP random-orientation representatives per candidate, match = max over shifts +-3 ms and the
NE_PL = 256 placement draws of the point's rank-r physical directions, pre-selection by zero-shift free projection > PRE),
then its effectualness on the ne2 test set (cache/ecc_test_*: 400 normalized whitened strains at random extrinsics,
seed 77) against the (2,2)-only bank FF stored there, per e20 bin. Logs the placement growth (acceptance vs candidates
seen), which shows whether the pool limits the library.
Usage: FLOW=20 MC0=2.4 MCW=0.02 python ne3_place_ecc.py r theta POOLSEEDS (e.g. 8 0.95 21,22)
POOLSEEDS tokens: '23' base pool, '31e' targeted e in [0.1, 0.2], '33c' targeted e in [0.1, 0.2] and |chi1z| > 0.4 (ne2 E_LO/C1_MIN).
Env BASE=<ne3 npz> + BASEN=<number of leading pools it was placed on>: incremental placement (keep that library, place only
the candidates of the remaining pools, as n23). EVAL_ONLY=<ne3 npz>: no placement, evaluate that library. SIG=81,82: also
evaluate on the ecc_sig injection signals (sigma^3-weighted, 4000) -> <out>_sig.npz and json 'sig'. OUTSUF: output suffix."""
import os, sys, json, time
import numpy as np
sys.path.insert(0, '@RUNS@/precessing/scripts')
import pmsl  # noqa: E402
import nfw  # noqa: E402
fw = nfw.fw
r, theta = int(sys.argv[1]), float(sys.argv[2]); SEEDS = sys.argv[3].split(',')
BASE, BASEN, EVAL_ONLY = os.environ.get('BASE'), int(os.environ.get('BASEN', 0)), os.environ.get('EVAL_ONLY')
SIG = [x for x in os.environ.get('SIG', '').split(',') if x]; OUTSUF = os.environ.get('OUTSUF', '')
E_MAX = float(os.environ.get('E_MAX', 0.2)); K = int(os.environ.get('K', 400))
PRE = float(os.environ.get('PRE', 0.5)); NREP, NE_PL, NE_EV = 8, 256, 2048
TAG = f'{nfw.tag()}_e{E_MAX}'
T0 = time.time()
def log(*a):
    print(f'[{time.time()-T0:7.0f}s]', *a, flush=True)


PSUF = {'': '', 'e': '_elo0.1', 'c': '_elo0.1_c1m0.4', 'q': '_elo0.05_qm0.2', 'h': '_elo0.12', 's': os.environ.get('SSUF', '_sub5.0-5.5_c0.2')}   # pool tokens: '23' base pool, '31e' e in [0.1, 0.2], '33c' + |chi1z| > 0.4
def pool_file(tok):
    s = tok.rstrip('ecqhs'); return f'{nfw.NPROJ}/cache/ecc_pool_{TAG}{PSUF[tok[len(s):]]}_n6000_K{K}_s{s}.npz'
Ms, rows = [], []
for s in SEEDS:
    z = np.load(pool_file(s)); Ms.append(z['M']); rows.append(z['rows'])
n0 = sum(len(m) for m in Ms[:BASEN]) if BASE else 0
M = np.concatenate(Ms); prow = np.concatenate(rows); del Ms; n = len(M)
CAND = np.arange(n0, n)                       # candidates still to be placed (all, unless incremental)
if EVAL_ONLY:
    CAND = CAND[:0]
Q = np.zeros((n, r, K), np.complex64); W = np.zeros((n, 42, r), np.complex64); resid = np.zeros(n)
for c0 in range(0, n, 1000):
    q_, w_, re_ = pmsl.compress(M[c0:c0 + 1000].astype(np.complex128), r); Q[c0:c0 + 1000] = q_; W[c0:c0 + 1000] = w_; resid[c0:c0 + 1000] = re_
log('pool', n, f'per-point resid at r {r}: median', float(np.median(resid)), 'q99', float(np.quantile(resid, 0.99)))
B = np.load(f'{nfw.NPROJ}/cache/ecc_basis_{TAG}_K{K}.npz')['B'].astype(np.complex128)
taus = np.arange(-3e-3, 3e-3 + 1e-9, 2.5e-4); NT = len(taus)
FB = nfw.F
S = np.stack([(B * np.exp(2j * np.pi * FB * t)[None]) @ B.conj().T for t in taus])
rng = np.random.default_rng(17)
cpl = pmsl.ext_coeffs(fw.draw_extrinsic(NE_PL, rng)); cev = pmsl.ext_coeffs(fw.draw_extrinsic(NE_EV, rng))
nc = len(CAND); LOC = np.full(n, -1); LOC[CAND] = np.arange(nc)
V = np.zeros((nc * NREP, K), np.complex64)
for c0 in range(0, nc, 1000):
    cr = pmsl.ext_coeffs(fw.draw_extrinsic(min(1000, nc - c0) * NREP, rng)).reshape(-1, NREP, 42)
    V[c0 * NREP:(c0 + len(cr)) * NREP] = np.einsum('nei,nik->nek', cr, M[CAND[c0:c0 + len(cr)]]).reshape(-1, K)
del M
V /= np.linalg.norm(V, axis=1, keepdims=True)


def wnorm(j, c):
    w = c @ W[j]
    return (w / np.linalg.norm(w, axis=1, keepdims=True)).conj().T


def cover_update(i, cov):
    unc = np.nonzero(cov < theta)[0]
    if len(unc) == 0:
        return
    f0 = np.sqrt((np.abs(V[unc] @ Q[i].conj().T) ** 2).sum(axis=1))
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


order = CAND[np.random.default_rng(23).permutation(nc)]
cov = np.zeros(len(V)); lib = []; growth = []
if EVAL_ONLY:
    lib = list(np.load(EVAL_ONLY)['lib'])
elif BASE:
    lib = list(np.load(BASE)['lib']); assert max(lib) < n0
    for k_, i in enumerate(lib):
        cover_update(i, cov)
        if k_ % 2000 == 0:
            log(f'base cover {k_} / {len(lib)}: covered new reps {np.mean(cov >= theta):.3f}')
    log('base library', len(lib), 'covers', float(np.mean(cov >= theta)), 'of the new reps; candidates already covered',
        float(np.mean(cov.reshape(-1, NREP).min(1) >= theta)))
J0 = len(lib)
for k_, i in enumerate(order):
    if cov[LOC[i] * NREP:(LOC[i] + 1) * NREP].min() >= theta:
        continue
    lib.append(i); cover_update(i, cov)
    if len(lib) % 500 == 0:
        log(f'placed {len(lib)} after {k_ + 1} candidates')
    growth.append((k_ + 1, len(lib)))
lib = np.array(lib); J = len(lib); log('library J', J, 'of', n, 'candidates; added', J - J0, 'of', nc)
growth = growth or [(0, J)]
del V
# ---- effectualness: ne2 test set (400, with the bank FF) and optionally the ecc_sig injection signals ----
B64 = B.astype(np.complex64); BH64 = np.ascontiguousarray(B64.conj().T); taus_t = np.arange(-5e-3, 5e-3 + 1e-9, 2.5e-4); QL = Q[lib]; Wn = {}
PH_T = np.stack([np.exp(2j * np.pi * FB * t) for t in taus_t]).astype(np.complex64)


def evaluate(X, name):
    free, phys = np.zeros(len(X)), np.zeros(len(X))
    for c0 in range(0, len(X), 200):
        Xc = X[c0:c0 + 200].astype(np.complex64)
        Cs = np.stack([(Xc * PH_T[t][None]) @ BH64 for t in range(len(taus_t))])   # NT x nc x K
        for ii in range(len(Xc)):
            i = c0 + ii
            f0 = np.sqrt((np.abs(np.einsum('k,jrk->jr', Cs[len(taus_t) // 2, ii], QL.conj())) ** 2).sum(axis=1))
            cand = np.nonzero(f0 > min(PRE, f0.max() * 0.8))[0]
            Y = np.einsum('tk,jrk->tjr', Cs[:, ii], QL[cand].conj())
            fr2 = (np.abs(Y) ** 2).sum(axis=2); free[i] = np.sqrt(fr2.max())
            best = 0.
            for o in np.argsort(-fr2.ravel()):
                if fr2.ravel()[o] <= best ** 2:
                    break
                t, jj = divmod(o, len(cand)); j = lib[cand[jj]]
                if j not in Wn:
                    Wn[j] = wnorm(j, cev)
                best = max(best, float(np.abs(Y[t, jj] @ Wn[j]).max()))
            phys[i] = best
            if i % 250 == 0:
                log(name, i, 'phys', round(best, 3), 'free', round(free[i], 3))
    return free, phys


zt = np.load(f'{nfw.NPROJ}/cache/ecc_test_{TAG}_n400.npz'); trow = zt['rows']; ff22 = zt['ff22']
cap = zt['cap']; sg = zt['sigma']; w3 = sg ** 3
free, phys = evaluate(zt['X'], 'test')

def wq(x, ww, q=0.01):
    o = np.argsort(x); c = np.cumsum(ww[o]) / ww.sum(); return float(x[o][np.searchsorted(c, q)])


res = dict(tag=TAG, r=r, theta=theta, K=K, n_pool=n, J=J, resid_median=float(np.median(resid)),
           acceptance_last1000=float((growth[-1][1] - next(g[1] for g in growth if g[0] >= growth[-1][0] - 1000)) / 1000) if growth[-1][0] > 1000 else None,
           growth=growth[::max(1, len(growth) // 60)], bins={})
for lo, hi in [(0, 0.03), (0.03, 0.08), (0.08, 0.14), (0.14, 0.2), (0, 0.2)]:
    m = (trow[:, 4] >= lo) & (trow[:, 4] < hi + (1e-9 if hi == 0.2 else 0))
    o = dict(n=int(m.sum()), lib_median=float(np.median(phys[m])), lib_min=float(phys[m].min()), lib_q10=float(np.quantile(phys[m], 0.1)),
             lib_frac_lt_0p9=float(np.mean(phys[m] < 0.9)), bank_median=float(np.median(ff22[m])), bank_min=float(ff22[m].min()),
             bank_frac_lt_0p9=float(np.mean(ff22[m] < 0.9)), cap_median=float(np.median(cap[m])),
             lib_q01_w=wq(phys[m], w3[m]), bank_q01_w=wq(ff22[m], w3[m]), lib_ff3_w=float((w3[m] * phys[m] ** 3).sum() / w3[m].sum()),
             bank_ff3_w=float((w3[m] * ff22[m] ** 3).sum() / w3[m].sum()))
    res['bins'][f'{lo}-{hi}'] = o
    log(f'e in [{lo}, {hi}): n {o["n"]} lib median {o["lib_median"]:.3f} q10 {o["lib_q10"]:.3f} min {o["lib_min"]:.3f} <0.9 {o["lib_frac_lt_0p9"]:.2f}'
        f' | bank median {o["bank_median"]:.3f} min {o["bank_min"]:.3f} <0.9 {o["bank_frac_lt_0p9"]:.2f} | <ff^3>_w lib {o["lib_ff3_w"]:.3f} bank {o["bank_ff3_w"]:.3f}')
out = f'{nfw.NPROJ}/results/ne3_{TAG}_r{r}_th{theta}_s{"-".join(map(str, SEEDS))}{OUTSUF}'
if SIG:
    Xs, ss, rs = [], [], []
    for sd in SIG:
        zs = np.load(f'{nfw.NPROJ}/cache/ecc_sig_{TAG}{os.environ.get("SIGSUF", "")}_n2000_s{sd}.npz'); Xs.append(zs['X']); ss.append(zs['sigma']); rs.append(zs['rows'])
    Xs = np.concatenate(Xs); ss = np.concatenate(ss); rs = np.concatenate(rs)
    fs, ps = evaluate(Xs, 'sig'); del Xs; ws = ss ** 3; rg_ = np.random.default_rng(0); res['sig'] = {}
    for nm, m in [('all', np.ones(len(ps), bool)), ('e>0.1', rs[:, 4] > 0.1), ('e<0.05', rs[:, 4] < 0.05),
                  ('e>0.1&|c1|>0.4', (rs[:, 4] > 0.1) & (np.abs(rs[:, 2]) > 0.4))]:
        if not m.any(): continue
        ii = np.nonzero(m)[0]; bt = [wq(ps[b_], ws[b_]) for b_ in rg_.choice(ii, (300, len(ii)))]
        res['sig'][nm] = dict(n=len(ii), w_frac=float(ws[m].sum() / ws.sum()), lib_q01_w=wq(ps[m], ws[m]), lib_q01_w_std=float(np.std(bt)),
                              lib_q02_w=wq(ps[m], ws[m], 0.02), lib_q05_w=wq(ps[m], ws[m], 0.05), free_q01_w=wq(fs[m], ws[m]),
                              lib_frac_lt_0p9=float(np.mean(ps[m] < 0.9)), lib_ff3_w=float((ws[m] * ps[m] ** 3).sum() / ws[m].sum()))
        log('sig', nm, res['sig'][nm])
    np.savez(out + '_sig.npz', phys=ps, free=fs, sigma=ss, rows=rs)
json.dump(res, open(out + '.json', 'w'), indent=1)
np.savez(out + '.npz', lib=lib, phys=phys, free=free, ff22=ff22, rows=trow)
log('done')
