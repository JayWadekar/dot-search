"""E7 harness (= e5_harness + library H + anomaly-max variant: full/profile/local also with the mean anomaly
maximized over the grid instead of averaged; keys mlrA, maxjA, localA). E5 harness (adapted from precessing/scripts/p3_harness.py, SVD statistic only): Gaussian noise segments and
injections for an eccentric (E) or quasi-circular (CHM, C22) mode-subspace library at BBH_4.
Marginalized statistic as p3: per point j, L_j = ln sum_e pi_je exp g(|x_je|), pi_je ~ w_j ||v_je||^3, with the
extrinsic draws e = (orientation, mean-anomaly grid index n) (n uniform), amplitude (A^-4, A_min 4) and phase analytic,
time maximized. Stored: mlr = 2 ln sum_j e^{L_j} (full), maxj = 2 max_j L_j (profiled), local (LOCAL m around the
dominant-direction locator), gate (E_k), x1. Noise: pre-gate as p3 (E5 > 21.16 or x1 in the per-segment top 1.5%).
Same noise realizations (seeds) as p3 for every library; same injections for every library.
Usage: POP=1 LIB=<libname> e5_harness.py noise|inj START COUNT [INJKIND]
  LIB names a config in LIBS below."""
import os, sys, time
import numpy as np
import numba
import scipy.fft as sfft
from scipy.special import i0e, logsumexp
import esw
fw = esw.fw; pmsl = esw.pmsl
LIBS = {   # name: (pool file, K, r, weights-population kind)
    'E': (os.environ.get('E_POOL', ''), int(os.environ.get('E_K', 0) or 0), int(os.environ.get('E_R', 0) or 0), 'E'),
    'CHM': (os.environ.get('CHM_POOL', ''), int(os.environ.get('CHM_K', 0) or 0), int(os.environ.get('CHM_R', 0) or 0), 'CHM'),
    'C22': (os.environ.get('C22_POOL', ''), int(os.environ.get('C22_K', 0) or 0), 1, 'C22'),
    'H': (os.environ.get('H_POOL', ''), int(os.environ.get('H_K', 0) or 0), int(os.environ.get('H_R', 0) or 0), 'H'),
}
LIBN = os.environ['LIB']; PF, K, R, WK = LIBS[LIBN]
MODE, START, COUNT = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
INJ = sys.argv[4] if len(sys.argv) > 4 else 'E'
NE, A_MIN = int(os.environ.get('NE', 256)), 4.0
KG = [k for k in [5, 10, 20, 40] if k <= K]
E5_PRE, DIR_PRE = 21.16, 0.015
OUT = f'{esw.EPROJ}/results/e7{esw.BS}_{LIBN}' + os.environ.get('OUTSUF', ''); os.makedirs(OUT, exist_ok=True)
T0 = time.time()
def log(*a):
    print(f'[{time.time()-T0:7.0f}s]', *a, flush=True)

tag = os.path.basename(PF).replace('.npz', '')
lib = np.load(f'{esw.EPROJ}/results/e4_lib_{tag}_K{K}_r{R}_theta0.95.npy')
cpath = f'{OUT}/libC_K{K}.npy'          # library subset of the pool (avoids loading the full pool per worker)
if not os.path.exists(cpath):
    np.save(cpath, np.load(f'{esw.EPROJ}/cache/{PF}')['C'][lib][..., :K])
C = np.load(cpath).astype(np.complex128); J, NL = C.shape[:2]
Q, W, _ = pmsl.compress(C.reshape(J, NL * 42, K), R); W = W.reshape(J, NL, 42, R)
bkind = PF.split('_b')[1].split('_')[0]
B, _ = esw.cached_basis(esw.IB, 8000, 12, 400, bkind); BK = np.ascontiguousarray(B[:K])
esw.init_worker(esw.IB); f = esw._G['f']; i0, i1 = fw.band(esw.IB); L = i1 - i0; N = fw.FFTSIZE
# population weights w_j: Voronoi masses of the library's own population (training half, physical signals)
wpath = f'{OUT}/lib_weights.npy'
if os.path.exists(wpath):
    wj = np.load(wpath)
else:
    Wp, _, _, _ = esw.cached_signals(esw.IB, 'train', 8000, 33, WK)
    V = (Wp @ BK.conj().T).astype(np.complex128); V /= np.linalg.norm(V, axis=1, keepdims=True); del Wp
    best = np.zeros(len(V)); arg = np.zeros(len(V), int)
    QF = Q.reshape(-1, K).conj().T.astype(np.complex64)
    for t in np.arange(-3e-3, 3e-3 + 1e-9, 5e-4):
        St = (BK * np.exp(2j * np.pi * f * t)[None]) @ BK.conj().T
        for c0 in range(0, len(V), 4000):
            sl = slice(c0, c0 + 4000); Vs = (V[sl] @ St).astype(np.complex64)
            x = (np.abs(Vs @ QF) ** 2).reshape(len(Vs), J, R).sum(axis=2)
            jm = x.argmax(axis=1); xm = x[np.arange(len(Vs)), jm]; bs = best[sl]; ag = arg[sl]
            u = xm > bs; bs[u] = xm[u]; ag[u] = jm[u]; best[sl] = bs; arg[sl] = ag
    wj = np.bincount(arg, minlength=J).astype(float); wj = np.maximum(wj, 0.5); wj /= wj.sum()
    np.save(wpath, wj)
rng_e = np.random.default_rng(99)
ce = pmsl.ext_coeffs(fw.draw_extrinsic(NE, rng_e)); ne_idx = rng_e.integers(0, NL, NE)
o_ = np.argsort(ne_idx, kind='stable'); ce, ne_idx = ce[o_], ne_idx[o_]       # group draws by anomaly index
GB = np.searchsorted(ne_idx, np.arange(NL + 1)).astype(np.int64)
w_je = np.einsum('ea,jear->jre', ce, W[:, ne_idx])                 # J x R x NE
n2 = (np.abs(w_je) ** 2).sum(axis=1)
WN = np.ascontiguousarray((w_je.conj() / np.sqrt(n2)[:, None]).astype(np.complex64))
lw = 1.5 * np.log(n2) + np.log(wj)[:, None]; lw -= logsumexp(lw); LW = lw.astype(np.float32)
# anomaly-max: L_j^A = max_n [ln sum_{e in n} pi e^g - ln sum_{e in n} pi] + ln sum_e pi
CORR = np.full((J, NL), -np.inf, np.float32)
for g_ in range(NL):
    if GB[g_ + 1] > GB[g_]:
        CORR[:, g_] = logsumexp(lw, axis=1) - logsumexp(lw[:, GB[g_]:GB[g_ + 1]], axis=1)
QH = np.ascontiguousarray(Q.reshape(J * R, K).conj().T.astype(np.complex64))
Ag = np.linspace(A_MIN, 60, 4000); rg = np.linspace(0, 40, 8001)
lnint = (np.log(3 * A_MIN ** 3) - 4 * np.log(Ag)[None] - Ag[None] ** 2 / 2 + np.log(i0e(np.outer(rg, Ag))) + np.outer(rg, Ag))
GT = (logsumexp(lnint, axis=1) + np.log(Ag[1] - Ag[0])).astype(np.float32); INV = np.float32(1 / (rg[1] - rg[0]))
log('library', LIBN, tag, 'J', J, 'NL', NL, 'K', K, 'r', R, 'n_e', NE, 'weights min/max', wj.min(), wj.max())


@numba.njit(parallel=True, fastmath=True, cache=True)
def mlr_kernel(Y, WN, LW, gt, inv, out):
    T, J, R = Y.shape; NE = WN.shape[2]; ng = len(gt)
    for t in numba.prange(T):
        for j in range(J):
            vmax = np.float32(-1e30); s = np.float32(0.)
            for e in range(NE):
                re = np.float32(0.); im = np.float32(0.)
                for k in range(R):
                    a = Y[t, j, k]; b = WN[j, k, e]
                    re += a.real * b.real - a.imag * b.imag
                    im += a.real * b.imag + a.imag * b.real
                x = np.sqrt(re * re + im * im) * inv
                ix = int(x)
                if ix > ng - 1:
                    ix = ng - 1
                v = gt[ix] + LW[j, e]
                if v > vmax:
                    s = s * np.exp(vmax - v) + np.float32(1.); vmax = v
                else:
                    s += np.exp(v - vmax)
            out[t, j] = vmax + np.log(s)


@numba.njit(parallel=True, fastmath=True, cache=True)
def mlr_kernel2(Y, WN, LW, gt, inv, GB, CORR, out, outA):
    T, J, R = Y.shape; ng = len(gt); NG = len(GB) - 1
    for t in numba.prange(T):
        for j in range(J):
            tmax = np.float32(-1e30); ts = np.float32(0.); amax = np.float32(-1e30)
            for g in range(NG):
                vmax = np.float32(-1e30); s = np.float32(0.)
                for e in range(GB[g], GB[g + 1]):
                    re = np.float32(0.); im = np.float32(0.)
                    for k in range(R):
                        a = Y[t, j, k]; b = WN[j, k, e]
                        re += a.real * b.real - a.imag * b.imag
                        im += a.real * b.imag + a.imag * b.real
                    x = np.sqrt(re * re + im * im) * inv
                    ix = int(x)
                    if ix > ng - 1:
                        ix = ng - 1
                    v = gt[ix] + LW[j, e]
                    if v > vmax:
                        s = s * np.exp(vmax - v) + np.float32(1.); vmax = v
                    else:
                        s += np.exp(v - vmax)
                if GB[g + 1] > GB[g]:
                    lg = vmax + np.log(s)
                    if lg + CORR[j, g] > amax:
                        amax = lg + CORR[j, g]
                    if lg > tmax:
                        ts = ts * np.exp(tmax - lg) + np.float32(1.); tmax = lg
                    else:
                        ts += np.exp(lg - tmax)
            out[t, j] = tmax + np.log(ts); outA[t, j] = amax


U1H = np.ascontiguousarray(Q[:, 0].conj().T.astype(np.complex64))
NB = np.argsort(-np.abs(Q[:, 0] @ Q[:, 0].conj().T), axis=1)
MLOC = [16, 32, 64]


def stats_from_Z(Zt, pregate):
    T = len(Zt)
    out = {'mlr': np.full(T, -np.inf, np.float32), 'maxj': np.full(T, -np.inf, np.float32),
           'x1': np.empty(T, np.float32), 'j1': np.empty(T, np.int32), 'local': np.full((T, len(MLOC)), -np.inf, np.float32),
           'mlrA': np.full(T, -np.inf, np.float32), 'maxjA': np.full(T, -np.inf, np.float32), 'localA': np.full((T, len(MLOC)), -np.inf, np.float32)}
    for c in range(0, T, 8192):
        Zc = Zt[c:c + 8192]; n = len(Zc)
        x1 = np.abs(Zc @ U1H) ** 2; j1 = x1.argmax(axis=1)
        out['x1'][c:c + n] = x1[np.arange(n), j1]; out['j1'][c:c + n] = j1
    cs = np.cumsum(np.abs(Zt) ** 2, axis=1)
    out['gate'] = cs[:, np.array(KG) - 1].astype(np.float32)
    pre = ((out['gate'][:, 0] > E5_PRE) | (out['x1'] >= np.quantile(out['x1'], 1 - DIR_PRE))) if pregate else np.ones(T, bool)
    out['pre'] = pre
    rows = np.nonzero(pre)[0]
    for c in range(0, len(rows), 4096):
        rr = rows[c:c + 4096]; n = len(rr)
        Y = (Zt[rr] @ QH).reshape(-1, J, R)
        Lc = np.empty((n, J), np.float32); LA = np.empty((n, J), np.float32)
        mlr_kernel2(np.ascontiguousarray(Y), WN, LW, GT, INV, GB, CORR, Lc, LA)
        out['mlr'][rr] = 2 * logsumexp(Lc, axis=1); out['maxj'][rr] = 2 * Lc.max(axis=1)
        out['mlrA'][rr] = 2 * logsumexp(LA, axis=1); out['maxjA'][rr] = 2 * LA.max(axis=1)
        j1 = out['j1'][rr].astype(np.int64)
        for im, m in enumerate(MLOC):
            out['local'][rr, im] = 2 * logsumexp(np.take_along_axis(Lc, NB[j1, :min(m, J)], axis=1), axis=1)
            out['localA'][rr, im] = 2 * logsumexp(np.take_along_axis(LA, NB[j1, :min(m, J)], axis=1), axis=1)
    return out


def ifft_rows(n_fd, F):
    X = np.zeros((len(F), N), np.complex64); X[:, i0:i1] = n_fd[None] * F.conj()
    return sfft.ifft(X, axis=1, workers=8, overwrite_x=True) * N


if MODE == 'noise':
    for iseg in range(START, START + COUNT):
        path = f'{OUT}/noise_seg{iseg}.npz'
        if os.path.exists(path):
            continue
        t0 = time.time()
        rng = np.random.default_rng(5000 + iseg)
        n_fd = (rng.standard_normal(L) + 1j * rng.standard_normal(L)).astype(np.complex64)
        st = stats_from_Z(np.ascontiguousarray(ifft_rows(n_fd, BK).T), True)
        np.savez(path, pre=st['pre'], mlr=st['mlr'], maxj=st['maxj'], gate=st['gate'].astype(np.float16), x1=st['x1'],
                 j1=st['j1'], local=st['local'], mlrA=st['mlrA'], maxjA=st['maxjA'], localA=st['localA'])
        log('segment', iseg, f'{time.time()-t0:.0f}s', 'pre frac', round(float(st['pre'].mean()), 4), 'max MLR', st['mlr'].max())
else:
    esw.pfw.POP = True
    SEED = int(os.environ.get('INJSEED', 23)); OFF = (SEED - 23) * 4000        # extra injection sets: other seeds
    H, sh, rh, eh = esw.cached_signals(esw.IB, 'test', 4000, SEED, INJ)
    rng = np.random.default_rng(7 + SEED - 23); n = len(H)
    u = rng.uniform(size=n); rho = 1 / (1 / 4.0 - u * (1 / 4.0 - 1 / 40.0)); wimp = rho ** -2
    tau0 = rng.uniform(0, fw.DT, n)
    Mw = 40; tm = np.arange(-Mw, Mw + 1) * fw.DT
    E = np.exp(2j * np.pi * np.outer(tm, f)).astype(np.complex64)
    sel = list(range(START, min(START + COUNT, n))); acc = {}
    BKH = np.ascontiguousarray(BK.conj().T); Dm = np.empty_like(E); Zb = np.empty((len(E), K), np.complex64)
    for k, i in enumerate(sel):
        if k % 100 == 0:
            log('inj', k, 'of', len(sel))
        rng_i = np.random.default_rng(10 ** 6 + OFF + i)
        n_fd = (rng_i.standard_normal(L) + 1j * rng_i.standard_normal(L)).astype(np.complex64)
        d = rho[i] * H[i] * np.exp(-2j * np.pi * f * tau0[i]).astype(np.complex64) + n_fd
        np.multiply(E, d[None], out=Dm); np.matmul(Dm, BKH, out=Zb)
        st = stats_from_Z(Zb, False)
        for kk in ['mlr', 'maxj', 'local', 'gate', 'x1', 'mlrA', 'maxjA', 'localA']:
            acc.setdefault(kk, []).append(st[kk])
    np.savez(f'{OUT}/inj_{INJ}_{START + OFF}.npz', idx=np.array(sel) + OFF, rho=rho[sel], wimp=wimp[sel], sigma=sh[sel], e=rh[sel, 4],
             rows=rh[sel], ext=eh[sel], tau0=tau0[sel], noise_seed=10 ** 6 + OFF + np.array(sel), inj_seed=SEED, **{kk: np.stack(v) for kk, v in acc.items()})
log('done')
