"""T13 harness: gated MargSVD statistic of the TEOB-Dali eccentric + precessing + HM (TP) mean-anomaly-marginalized library at BBH_2,
on the p3 / e7 noise segments and on TP injections. Adapted from e7_harness.py (same marginalized likelihood, same
amplitude prior A^-4 (A_min 4) with analytic phase, same draws convention: NE draws = (orientation, anomaly grid index), weights
pi_je ~ w_j ||v_je||^3, w_j = Voronoi masses of the TP training population s12).
Only the gated statistic is computed (the plotted configuration): E5 = sum_{k<5} |Z_k|^2 (gate) -> DIR locator j1 =
argmax_j |<U1_j, Z>|^2 (U1_j = top direction of point j) -> LOCAL64 = 2 ln sum_{j in 64 nearest of j1} e^{L_j}.
Noise: LOCAL64 / x1 only where E5 > 21.16 (the noise pass-1e-3 threshold of E5 is ~29.6 for any orthonormal basis); gate stored for
all samples. Injections (all 81 time samples, +-40): gate, x1, local. The full (all-J) statistic is not computed (J ~ 1e4).
Library: env LIBC = (J, NZ, 42, K) complex64 coefficient file on the TP basis (cache/basis_..._g0.1_n8000_s12_k400 [:K]),
NE (512), R (8), OUT name env TAGH. Injections SET T<seed> (clean TP test sets, seeds 23, 24, ...): OFF = (seed - 23) * 2000,
rho / tau0 from default_rng(7 + seed - 23) (as e7 / q1), noise default_rng(10**6 + 10**5 + OFF + i) (t13_bank.py identical).
Usage: POP=1 GCUT=0.1 LIBC=... TAGH=... python t13_harness.py noise START COUNT | inj T<seed> START COUNT"""
import os, sys, time
import numpy as np
import numba
import scipy.fft as sfft
from scipy.special import i0e, logsumexp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tew  # noqa: E402
fw, pmsl = tew.fw, tew.pmsl
T0 = time.time()
def log(*a):
    print(f'[{time.time()-T0:7.0f}s]', *a, flush=True)
MODE = sys.argv[1]
NE, A_MIN, R, MLOC = int(os.environ.get('NE', 512)), 4.0, int(os.environ.get('R', 8)), 64
E5_PRE = 21.16
LIBC = os.environ['LIBC']; OUT = f'{tew.EPROJ}/results/t13_{os.environ["TAGH"]}'; os.makedirs(OUT, exist_ok=True)
fw._init_worker(2, 0); f = fw._G['f']; i0, i1 = fw.band(2); L = i1 - i0; N = fw.FFTSIZE
if int(os.environ.get('NBLAS', 1)) > 1:   # fw._init_worker sets threadpool_limits(1)
    from threadpoolctl import threadpool_limits; threadpool_limits(int(os.environ['NBLAS']))
C = np.load(LIBC, mmap_mode='r'); J, NL, _, K = C.shape
BK = np.ascontiguousarray(np.load(f'{tew.EPROJ}/cache/basis_BBH_2_TP_pop_e0.4_f10_g0.1_n8000_s12_k400.npz')['B'][:K]).astype(np.complex64)
qpath = f'{OUT}/QW_r{R}.npz'
if os.path.exists(qpath):
    _z = np.load(qpath); Q, W = _z['Q'], _z['W']
else:
    Q = np.zeros((J, R, K), np.complex64); W = np.zeros((J, NL * 42, R), np.complex64)
    for c0 in range(0, J, 200):
        q_, w_, _ = pmsl.compress(np.array(C[c0:c0 + 200]).reshape(-1, NL * 42, K).astype(np.complex128), R)
        Q[c0:c0 + 200] = q_; W[c0:c0 + 200] = w_
    np.savez(qpath, Q=Q, W=W)
W = W.reshape(J, NL, 42, R); log('library', LIBC, 'J', J, 'NL', NL, 'K', K, 'R', R)
# population weights: Voronoi masses of the TP training population (s12, 8000; physical signals), free rank-R fit +-3 ms
WSOFT = float(os.environ.get('WSOFT', 0))   # >0: soft Voronoi: each training signal splits its unit mass equally over all points with
wpath = f'{OUT}/lib_weights' + (f'_soft{WSOFT:g}' if WSOFT > 0 else '') + '.npy'   # match >= its best match - WSOFT (region mass = population mass for any J)
if os.path.exists(wpath):
    wj = np.load(wpath)
elif WSOFT > 0:
    Wp = np.load(f'{tew.EPROJ}/cache/sig_BBH_2_train_TP_pop_e0.4_f10_g0.1_n8000_s12.npz')['W']
    V = (Wp @ BK.conj().T).astype(np.complex64); V /= np.linalg.norm(V, axis=1, keepdims=True); del Wp
    QF = np.ascontiguousarray(Q.reshape(-1, K).conj().T); wj = np.zeros(J); best = np.zeros(len(V)); nsh = np.zeros(len(V))
    Sts = [((BK * np.exp(2j * np.pi * f * t)[None]) @ BK.conj().T).astype(np.complex64) for t in np.arange(-3e-3, 3e-3 + 1e-9, 5e-4)]
    for c0 in range(0, len(V), 500):
        sl = slice(c0, c0 + 500); xm = np.zeros((len(V[sl]), J), np.float32)
        for St in Sts:
            np.maximum(xm, (np.abs((V[sl] @ St) @ QF) ** 2).reshape(-1, J, R).sum(axis=2), out=xm)
        m = np.sqrt(xm); mb = m.max(axis=1, keepdims=True); sel = m >= mb - WSOFT; ns = sel.sum(axis=1)
        wj += (sel / ns[:, None]).sum(axis=0); best[sl] = mb[:, 0] ** 2; nsh[sl] = ns
    log('soft weights: points with mass', int((wj > 0).sum()), 'of', J, 'median points per signal', float(np.median(nsh)))
    wj = np.maximum(wj, 0.5 * wj[wj > 0].min()); wj /= wj.sum(); np.save(wpath, wj)
    log('weights: median train fit', float(np.sqrt(np.median(best))))
    wj = np.load(wpath)
else:
    Wp = np.load(f'{tew.EPROJ}/cache/sig_BBH_2_train_TP_pop_e0.4_f10_g0.1_n8000_s12.npz')['W']
    V = (Wp @ BK.conj().T).astype(np.complex64); V /= np.linalg.norm(V, axis=1, keepdims=True); del Wp
    best = np.zeros(len(V)); arg = np.zeros(len(V), int); QF = np.ascontiguousarray(Q.reshape(-1, K).conj().T)
    for t in np.arange(-3e-3, 3e-3 + 1e-9, 5e-4):
        St = ((BK * np.exp(2j * np.pi * f * t)[None]) @ BK.conj().T).astype(np.complex64)
        for c0 in range(0, len(V), 1000):
            sl = slice(c0, c0 + 1000); x = (np.abs((V[sl] @ St) @ QF) ** 2).reshape(-1, J, R).sum(axis=2)
            jm = x.argmax(axis=1); xm = x[np.arange(len(jm)), jm]; bs = best[sl]; ag = arg[sl]
            u = xm > bs; bs[u] = xm[u]; ag[u] = jm[u]; best[sl] = bs; arg[sl] = ag
    wj = np.bincount(arg, minlength=J).astype(float); wj = np.maximum(wj, 0.5); wj /= wj.sum(); np.save(wpath, wj)
    log('weights: median train fit', float(np.sqrt(np.median(best))))
rng_e = np.random.default_rng(99)
ce = pmsl.ext_coeffs(fw.draw_extrinsic(NE, rng_e)).astype(np.complex64); ne_idx = rng_e.integers(0, NL, NE)
WN = np.zeros((J, R, NE), np.complex64); LW = np.zeros((J, NE), np.float32)
for c0 in range(0, J, 500):
    w_je = np.einsum('ea,jear->jre', ce, W[c0:c0 + 500, ne_idx]); n2 = (np.abs(w_je) ** 2).sum(axis=1)
    z_ = n2 <= 0; n2s = np.where(z_, 1.0, n2)   # zeroed artifact slices (t23_cleanlibc): zero prior (WN 0, LW -inf)
    WN[c0:c0 + 500] = np.where(z_[:, None], 0, w_je.conj() / np.sqrt(n2s)[:, None]); LW[c0:c0 + 500] = np.where(z_, -np.inf, 1.5 * np.log(n2s) + np.log(wj[c0:c0 + 500])[:, None])
LW -= np.float32(logsumexp(LW.astype(np.float64)))
del W
QH = np.ascontiguousarray(Q.reshape(J * R, K).conj().T)                 # K x J R
U1H = np.ascontiguousarray(Q[:, 0].conj().T)                             # K x J
npath = f'{OUT}/nb{MLOC}.npy'                                            # 64 nearest points by |<U1_j, U1_k>|
if os.path.exists(npath):
    NB = np.load(npath)
else:
    NB = np.zeros((J, MLOC), np.int32); U1 = Q[:, 0]
    for c0 in range(0, J, 1000):
        s_ = np.abs(U1[c0:c0 + 1000] @ U1.conj().T)
        p_ = np.argpartition(-s_, MLOC, axis=1)[:, :MLOC]; o_ = np.argsort(-np.take_along_axis(s_, p_, 1), axis=1)
        NB[c0:c0 + 1000] = np.take_along_axis(p_, o_, 1)
    np.save(npath, NB)
Ag = np.linspace(A_MIN, 60, 4000); rg = np.linspace(0, 40, 8001)
lnint = (np.log(3 * A_MIN ** 3) - 4 * np.log(Ag)[None] - Ag[None] ** 2 / 2 + np.log(i0e(np.outer(rg, Ag))) + np.outer(rg, Ag))
GT = (logsumexp(lnint, axis=1) + np.log(Ag[1] - Ag[0])).astype(np.float32); INV = np.float32(1 / (rg[1] - rg[0]))
log('setup done; NE', NE, 'weights min/max', wj.min(), wj.max())


@numba.njit(parallel=True, fastmath=True, cache=True)
def local_kernel(Z, QH, WN, LW, NB, j1, gt, inv, R, out):
    """out[t] = 2 ln sum_{j in NB[j1[t]]} exp L_j(Z[t]),  L_j = ln sum_e exp(gt(|<y_j, wn_je>|) + LW_je),  y_j = Z[t] Q_j^H."""
    T, K = Z.shape; M = NB.shape[1]; NE = WN.shape[2]; ng = len(gt)
    for t in numba.prange(T):
        tot_m = np.float32(-1e30); tot_s = np.float32(0.)
        y = np.empty(R, np.complex64)
        for mm in range(M):
            j = NB[j1[t], mm]
            for k in range(R):
                acc = np.complex64(0.)
                for q in range(K):
                    acc += Z[t, q] * QH[q, j * R + k]
                y[k] = acc
            vmax = np.float32(-1e30); s = np.float32(0.)
            for e in range(NE):
                re = np.float32(0.); im = np.float32(0.)
                for k in range(R):
                    a = y[k]; b = WN[j, k, e]
                    re += a.real * b.real - a.imag * b.imag
                    im += a.real * b.imag + a.imag * b.real
                ix = int(np.sqrt(re * re + im * im) * inv)
                if ix > ng - 1:
                    ix = ng - 1
                v = gt[ix] + LW[j, e]
                if v > vmax:
                    s = s * np.exp(vmax - v) + np.float32(1.); vmax = v
                else:
                    s += np.exp(v - vmax)
            lj = vmax + np.log(s)
            if lj > tot_m:
                tot_s = tot_s * np.exp(tot_m - lj) + np.float32(1.); tot_m = lj
            else:
                tot_s += np.exp(lj - tot_m)
        out[t] = 2 * (tot_m + np.log(tot_s))


def stats_from_Z(Zt, pregate):
    T = len(Zt); gate = (np.abs(Zt[:, :5]) ** 2).sum(axis=1).astype(np.float32)
    rows = np.nonzero(gate > E5_PRE)[0] if pregate else np.arange(T)
    x1 = np.full(T, np.nan, np.float32); j1 = np.full(T, -1, np.int32); loc = np.full(T, -np.inf, np.float32)
    for c in range(0, len(rows), 2048):
        rr = rows[c:c + 2048]; Zc = np.ascontiguousarray(Zt[rr], dtype=np.complex64); a = np.abs(Zc @ U1H) ** 2; jj = a.argmax(axis=1).astype(np.int32)
        x1[rr] = a[np.arange(len(rr)), jj]; j1[rr] = jj
        o = np.empty(len(rr), np.float32); local_kernel(Zc, QH, WN, LW, NB, jj, GT, INV, R, o); loc[rr] = o
    return dict(gate=gate, x1=x1, j1=j1, local=loc)


def ifft_rows(n_fd, F):
    X = np.zeros((len(F), N), np.complex64); X[:, i0:i1] = n_fd[None] * F.conj()
    return sfft.ifft(X, axis=1, workers=int(os.environ.get('FFTW', 4)), overwrite_x=True) * N


if MODE == 'noise':
    START, COUNT = int(sys.argv[2]), int(sys.argv[3])
    for iseg in range(START, START + COUNT):
        path = f'{OUT}/noise_seg{iseg}.npz'
        if os.path.exists(path):
            continue
        t0 = time.time()
        rng = np.random.default_rng(5000 + iseg)
        n_fd = (rng.standard_normal(L) + 1j * rng.standard_normal(L)).astype(np.complex64)
        st = stats_from_Z(np.ascontiguousarray(ifft_rows(n_fd, BK).T), True)
        np.savez(path, gate=st['gate'].astype(np.float16), pre=st['j1'] >= 0, x1=st['x1'], j1=st['j1'], local=st['local'])
        log('segment', iseg, f'{time.time()-t0:.0f}s', 'pre frac', round(float((st['j1'] >= 0).mean()), 4), 'max local', float(st['local'].max()))
else:
    SET, START, COUNT = sys.argv[2], int(sys.argv[3]), int(sys.argv[4]); SEED = int(SET[1:]); OFF = (SEED - 23) * 2000
    z = np.load(f'{tew.EPROJ}/cache/sig_BBH_2_test_TP_pop_e0.4_f10_g0.1_n2000_s{SEED}.npz'); H, sh, rh = z['W'], z['sigma'], z['rows']
    rng = np.random.default_rng(7 + SEED - 23); n = len(H)
    u = rng.uniform(size=n); rho = 1 / (1 / 4.0 - u * (1 / 4.0 - 1 / 40.0)); wimp = rho ** -2
    tau0 = rng.uniform(0, fw.DT, n)
    Mw = 40; tm = np.arange(-Mw, Mw + 1) * fw.DT
    E = np.exp(2j * np.pi * np.outer(tm, f)).astype(np.complex64); BKH = np.ascontiguousarray(BK.conj().T)
    sel = list(range(START, min(START + COUNT, n))); acc = {}
    for k, i in enumerate(sel):
        if k % 100 == 0:
            log('inj', k, 'of', len(sel))
        rng_i = np.random.default_rng(10 ** 6 + 10 ** 5 + OFF + i)
        n_fd = (rng_i.standard_normal(L) + 1j * rng_i.standard_normal(L)).astype(np.complex64)
        d = rho[i] * H[i] * np.exp(-2j * np.pi * f * tau0[i]).astype(np.complex64) + n_fd
        st = stats_from_Z((E * d[None]) @ BKH, False)
        for kk in ['gate', 'x1', 'local']:
            acc.setdefault(kk, []).append(st[kk])
    np.savez(f'{OUT}/inj_{SET}_{START + OFF}.npz', idx=np.array(sel) + OFF, rho=rho[sel], wimp=wimp[sel], sigma=sh[sel], e=rh[sel, 8],
             rows=rh[sel], tau0=tau0[sel], noise_seed=10 ** 6 + 10 ** 5 + OFF + np.array(sel), **{kk: np.stack(v) for kk, v in acc.items()})
log('done')
