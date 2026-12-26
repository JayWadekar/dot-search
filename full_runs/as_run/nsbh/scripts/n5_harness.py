"""N5: gated-only harness for the NSBH library (no full statistic on all noise samples, no baseline filters).
Per noise sample: K basis outputs (K FFTs), gates E5 and SUB_C x5 (C = 16, 64). Stage 2 (library) only where a
pre-gate passes: E5 or any SUB above its per-sample noise quantile 1 - PRE_P (PRE_P = 2e-2, thresholds from i.i.d.
CN(0,2) K-vectors, exact per-sample marginal). There: the full marginalized statistic MLR (all J points, n_e = 256),
its intrinsic profile maxj, and local marginalization over m in MLOC neighbours of the dominant-direction argmax.
Every gated scheme with pass fraction <= PRE_P is evaluated exactly as in precessing/p3_harness + p3_analyze;
the reference is (E5 | SUB16) at 1e-2 -> FULL (0.99-1.00 of the full statistic at BBH_2).
Usage: FLOW=.. MCW=.. python n5_harness.py KIND NP K r setup|noise|inj START COUNT"""
import os, sys, time
import numpy as np
import numba
import scipy.fft as sfft
from scipy.special import i0e, logsumexp
sys.path.insert(0, '@RUNS@/precessing/scripts')
import pmsl  # noqa: E402
import nfw  # noqa: E402
fw = nfw.fw
KIND, NP, K, R, MODE = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
START = int(sys.argv[6]) if len(sys.argv) > 6 else 0; COUNT = int(sys.argv[7]) if len(sys.argv) > 7 else 1
NE, A_MIN, PRE_P, MLOC, SUBS = 256, 4.0, 2e-2, [32, 64, 128], [16, 64]
THETA = os.environ.get('THETA', '0.95')
PSUF = f'{nfw.tag()}_{KIND}_n{NP}_K{K}_no48'
OUT = f'{nfw.NPROJ}/results/n5_{PSUF}_r{R}_th{THETA}'; os.makedirs(OUT, exist_ok=True)
T0 = time.time()
def log(*a):
    print(f'[{time.time()-T0:7.0f}s]', *a, flush=True)

z = np.load(f'{nfw.NPROJ}/cache/pool_{PSUF}.npz')
lib = np.load(f'{nfw.NPROJ}/results/n3_lib_{PSUF}_r{R}_theta{THETA}.npy')
Q, W, _ = pmsl.compress(pmsl.modes_from_pool(z['C'][lib], z['iota'], z['phi']), R); J = len(lib); del z
BK = np.ascontiguousarray(np.load(f'{nfw.NPROJ}/cache/basis_{nfw.tag()}_{KIND}_n8000_k3000.npz')['B'][:K])
L = len(nfw.F); N = nfw.FFTSIZE; i0, i1 = nfw.I0, nfw.I1
QH = np.ascontiguousarray(Q.reshape(J * R, K).conj().T.astype(np.complex64))
U1H = np.ascontiguousarray(Q[:, 0].conj().T.astype(np.complex64))

if MODE == 'setup' or not os.path.exists(f'{OUT}/setup.npz'):
    # population weights: Voronoi masses of the training signals (free rank-R projection, zero shift)
    Wt, _, _, _ = nfw.cached_signals('train', 8000, 11, KIND)
    Vt = (Wt @ BK.conj().T).astype(np.complex64); del Wt
    Vt /= np.linalg.norm(Vt, axis=1, keepdims=True)
    arg = np.empty(len(Vt), int)
    for c0 in range(0, len(Vt), 500):
        x = (np.abs(Vt[c0:c0 + 500] @ QH) ** 2).reshape(-1, J, R).sum(axis=2); arg[c0:c0 + 500] = x.argmax(axis=1)
    wj = np.bincount(arg, minlength=J).astype(float); wj = np.maximum(wj, 0.5); wj /= wj.sum()
    from p5sub import ksubspaces
    PS = {C: ksubspaces(Vt, C, 5) for C in SUBS}
    # per-sample noise thresholds of the pre-gate (i.i.d. CN(0,2) outputs)
    rn = np.random.default_rng(3); th = {}
    acc = {'e5': [], **{f's{C}': [] for C in SUBS}}
    for _ in range(10):
        Zn = (rn.standard_normal((50000, K)) + 1j * rn.standard_normal((50000, K))).astype(np.complex64)
        acc['e5'].append((np.abs(Zn[:, :5]) ** 2).sum(1))
        for C in SUBS:
            acc[f's{C}'].append((np.abs(Zn @ PS[C].reshape(-1, K).conj().T) ** 2).reshape(len(Zn), C, 5).sum(2).max(1))
    th = {k: float(np.quantile(np.concatenate(v), 1 - PRE_P)) for k, v in acc.items()}
    np.savez(f'{OUT}/setup.npz', wj=wj, **{f'P{C}': PS[C] for C in SUBS}, **{f'th_{k}': v for k, v in th.items()})
    log('setup J', J, 'weights max', wj.max(), 'pre thresholds', th)
    if MODE == 'setup':
        sys.exit(0)
S_ = np.load(f'{OUT}/setup.npz'); wj = S_['wj']; PS = {C: S_[f'P{C}'] for C in SUBS}
PRETH = {k[3:]: float(S_[k]) for k in S_.files if k.startswith('th_')}
PSH = {C: np.ascontiguousarray(PS[C].reshape(-1, K).conj().T) for C in SUBS}

ce = pmsl.ext_coeffs(fw.draw_extrinsic(NE, np.random.default_rng(99)))
w_je = np.einsum('ei,jir->jre', ce, W); n2 = (np.abs(w_je) ** 2).sum(axis=1)
WN = np.ascontiguousarray((w_je.conj() / np.sqrt(n2)[:, None]).astype(np.complex64)); del w_je
lw = 1.5 * np.log(n2) + np.log(wj)[:, None]; lw -= logsumexp(lw); LW = lw.astype(np.float32)
Ag = np.linspace(A_MIN, 60, 4000); rg = np.linspace(0, 40, 8001)
lnint = (np.log(3 * A_MIN ** 3) - 4 * np.log(Ag)[None] - Ag[None] ** 2 / 2 + np.log(i0e(np.outer(rg, Ag))) + np.outer(rg, Ag))
GT = (logsumexp(lnint, axis=1) + np.log(Ag[1] - Ag[0])).astype(np.float32); INV = np.float32(1 / (rg[1] - rg[0]))
SIM = np.abs(Q[:, 0] @ Q[:, 0].conj().T); NB = np.argsort(-SIM, axis=1)[:, :max(MLOC)]; del SIM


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


def gates(Zt):
    g = {'e5': (np.abs(Zt[:, :5]) ** 2).sum(1).astype(np.float32)}
    for C in SUBS:
        out = np.empty(len(Zt), np.float32)
        for c0 in range(0, len(Zt), 16384):
            y = np.abs(Zt[c0:c0 + 16384] @ PSH[C]) ** 2
            out[c0:c0 + 16384] = y.reshape(len(y), C, 5).sum(2).max(1)
        g[f's{C}'] = out
    return g


def stage2(Zp):
    """Zp (n, K) -> mlr, maxj (n,), local (n, len(MLOC)) and dominant-direction argmax j1."""
    n = len(Zp); mlr = np.empty(n, np.float32); maxj = np.empty(n, np.float32); loc = np.empty((n, len(MLOC)), np.float32)
    j1 = np.empty(n, np.int32)
    for c0 in range(0, n, 1024):
        Zc = Zp[c0:c0 + 1024]; m = len(Zc)
        j1[c0:c0 + m] = (np.abs(Zc @ U1H) ** 2).argmax(1)
        Y = np.ascontiguousarray((Zc @ QH).reshape(m, J, R)); Lc = np.empty((m, J), np.float32)
        mlr_kernel(Y, WN, LW, GT, INV, Lc)
        mlr[c0:c0 + m] = 2 * logsumexp(Lc, 1); maxj[c0:c0 + m] = 2 * Lc.max(1)
        for im, mm in enumerate(MLOC):
            loc[c0:c0 + m, im] = 2 * logsumexp(np.take_along_axis(Lc, NB[j1[c0:c0 + m], :mm], 1), 1)
    return mlr, maxj, loc, j1


def ifft_rows(n_fd):
    Zt = np.empty((N, K), np.complex64)
    for k0 in range(0, K, 64):
        X = np.zeros((min(64, K - k0), N), np.complex64); X[:, i0:i1] = n_fd[None] * BK[k0:k0 + 64].conj()
        Zt[:, k0:k0 + 64] = (sfft.ifft(X, axis=1, workers=int(os.environ.get('FFTW', 8)), overwrite_x=True) * N).T
    return Zt


if MODE == 'noise':
    for iseg in range(START, START + COUNT):
        path = f'{OUT}/noise_seg{iseg}.npz'
        if os.path.exists(path):
            continue
        rng = np.random.default_rng(5000 + iseg)
        n_fd = (rng.standard_normal(L) + 1j * rng.standard_normal(L)).astype(np.complex64)
        Zt = ifft_rows(n_fd); g = gates(Zt)
        pre = np.zeros(N, bool)
        for k_, v in g.items():
            pre |= v >= PRETH[k_]
        idx = np.nonzero(pre)[0]
        mlr, maxj, loc, j1 = stage2(np.ascontiguousarray(Zt[idx])); del Zt
        np.savez(path, idx=idx.astype(np.int32), mlr=mlr, maxj=maxj, local=loc, **{f'g_{k_}': v.astype(np.float16) for k_, v in g.items()})
        log('segment', iseg, 'pre frac', round(pre.mean(), 4), 'max mlr', float(mlr.max()))
elif MODE == 'inj':
    H, sh, _, _ = nfw.cached_signals('test', 2000, 22, KIND)
    H2, sh2, _, _ = nfw.cached_signals('test', 2000, 23, KIND)
    H = np.concatenate([H, H2]); sh = np.concatenate([sh, sh2]); del H2
    rng = np.random.default_rng(7); n = len(H)
    u = rng.uniform(size=n); rho = 1 / (1 / 4.0 - u * (1 / 4.0 - 1 / 40.0)); wimp = rho ** -2
    tau0 = rng.uniform(0, nfw.DT, n)
    Mw = 40; tm = np.arange(-Mw, Mw + 1) * nfw.DT
    E = np.exp(2j * np.pi * np.outer(tm, nfw.F)).astype(np.complex64)
    sel = list(range(START, min(START + COUNT, n))); acc = {}
    for i in sel:
        rng_i = np.random.default_rng(10 ** 6 + i)
        n_fd = (rng_i.standard_normal(L) + 1j * rng_i.standard_normal(L)).astype(np.complex64)
        d = rho[i] * H[i] * np.exp(-2j * np.pi * nfw.F * tau0[i]).astype(np.complex64) + n_fd
        Zt = np.ascontiguousarray((E * d[None]) @ BK.conj().T)
        g = gates(Zt); mlr, maxj, loc, j1 = stage2(Zt)
        for k_, v in [('mlr', mlr), ('maxj', maxj), ('local', loc), *[(f'g_{a}', b) for a, b in g.items()]]:
            acc.setdefault(k_, []).append(v)
    np.savez(f'{OUT}/inj_{START}.npz', idx=np.array(sel), rho=rho[sel], wimp=wimp[sel], sigma=sh[sel],
             **{k_: np.stack(v) for k_, v in acc.items()})
    log('inj done', START, len(sel))
