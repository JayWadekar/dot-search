"""P3 harness: Gaussian noise + injections for the precessing (P) or paired-aligned (Z) mode-subspace library, BBH_7 region.
Stores, per sample: the full marginalized statistic MLR (exact, all library points, n_e extrinsic draws), the
leading-SVD-dimension gate statistics G_k = sum_{i<k} |z_i|^2 (k in KG), and production BBH_7 (7/0 + 7/1 coarse grid)
P6 = max_j sum_3 |Z|^2 and PM = max_j marginalized_HM_scores (where P6 > THETA_PROD).
Noise convention as phase2: E|n_f|^2 = 2, so |<n, unit>|^2 ~ chi^2_2 and G_k ~ chi^2_{2k}.
Usage: python p3_harness.py TAG noise|inj start count"""
import os as _os
IB = int(_os.environ.get('IB', 7)); BS = '' if IB == 7 else f'_BBH{IB}'
import os, sys, time, json
import numpy as np
import numba
import scipy.fft as sfft
from scipy.special import i0e, logsumexp
import pfw, pmsl, prod_filters as pf
fw = pfw.fw
TAG, MODE, START, COUNT = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
K, R, NE, THETA_PROD, A_MIN = int(_os.environ.get('KB', 60)), int(_os.environ.get('RR', 5)), 256, 22.0, 4.0
KG = [5, 10, 15, 20, 30, 40, 60]
PS = _os.environ.get('PS', 'n6000_K100_no48')
# noise: full statistic only where E5 > E5_PRE (chi2_10 isf 0.02) or x1 in the per-segment top DIR_PRE fraction
E5_PRE, DIR_PRE = 21.16, 0.015
PREGATE = _os.environ.get('PREGATE', '0') == '1'
# optional subspace-cluster gate (p5sub): stored per sample; pre-gate also passes its per-segment top SUB_PRE fraction
SUB = _os.environ.get('SUB', '0') == '1'; SUB_PRE = 0.015
OUT = f'{pfw.PPROJ}/results/p3{BS}_{TAG}' + ('_pop' if pfw.POP else '') + _os.environ.get('OUTSUF', ''); os.makedirs(OUT, exist_ok=True)
# optional hooks (q21 low-q patch): BASISF basis file, TESTF injection set (W, sigma), WTRAINF population-weight training set (W),
# OUTSUF output-dir suffix, NOPROD=1 skip the production statistics. Defaults: unchanged behaviour.
BASISF, TESTF, WTRAINF = _os.environ.get('BASISF', ''), _os.environ.get('TESTF', ''), _os.environ.get('WTRAINF', '')
NOPROD = _os.environ.get('NOPROD', '0') == '1'
T0 = time.time()
def log(*a):
    print(f'[{time.time()-T0:7.0f}s]', *a, flush=True)

# ---------------- library
z = np.load(f'{pfw.PPROJ}/cache/pool_BBH_{IB}_{TAG}_{PS}.npz')
Mall = pmsl.modes_from_pool(z['C'][:, :, :K], z['iota'], z['phi'])
lib = np.load(f'{pfw.PPROJ}/results/p2y{BS}_lib_{TAG}_{PS}_K{K}_r{R}_theta0.95.npy')
Q, W, _ = pmsl.compress(Mall[lib], R); J = len(lib)
B = np.load(BASISF)['B'] if BASISF else pfw.cached_basis(IB, 8000, 12, 800, True)[0]; BK = np.ascontiguousarray(B[:K])
fw._init_worker(IB, 0); f = fw._G['f']; i0, i1 = fw.band(IB); L = i1 - i0; N = fw.FFTSIZE
# population weights w_j: Voronoi cells of the pool (4 physical reps per candidate, free projection, +-3 ms)
wpath = f'{OUT}/lib_weights.npy'
if os.path.exists(wpath):
    wj = np.load(wpath)
else:
    if pfw.POP:   # Voronoi masses of the astrophysical population (training half), physical signals
        prec = {'P': True, 'Z': 'Z', 'A': False}[TAG]
        Wp = np.load(WTRAINF)['W'] if WTRAINF else pfw.cached_signals(IB, 'train', 8000, 33, prec)[0]
        V = (Wp @ BK.conj().T).astype(np.complex128); V /= np.linalg.norm(V, axis=1, keepdims=True); del Wp
    else:
        rng = np.random.default_rng(31)
        crep = pmsl.ext_coeffs(fw.draw_extrinsic(len(Mall) * 4, rng)).reshape(len(Mall), 4, 42)
        V = np.einsum('nei,nik->nek', crep, Mall).reshape(-1, K); V /= np.linalg.norm(V, axis=1, keepdims=True)
    taus = np.arange(-3e-3, 3e-3 + 1e-9, 5e-4)
    best = np.zeros(len(V)); arg = np.zeros(len(V), int)
    for t in taus:
        St = (BK * np.exp(2j * np.pi * f * t)[None]) @ BK.conj().T
        QF = Q.reshape(-1, K).conj().T.astype(np.complex64)
        for c0 in range(0, len(V), 4000):
            sl = slice(c0, c0 + 4000); Vs = (V[sl] @ St).astype(np.complex64)
            x = (np.abs(Vs @ QF) ** 2).reshape(len(Vs), J, R).sum(axis=2)
            jm = x.argmax(axis=1); xm = x[np.arange(len(Vs)), jm]; bs = best[sl]; ag = arg[sl]
            u = xm > bs; bs[u] = xm[u]; ag[u] = jm[u]; best[sl] = bs; arg[sl] = ag
    wj = np.bincount(arg, minlength=J).astype(float); wj = np.maximum(wj, 0.5); wj /= wj.sum()
    np.save(wpath, wj)
# extrinsic draws, per-(j, e) normalized conjugate coefficients and log weights
ce = pmsl.ext_coeffs(fw.draw_extrinsic(NE, np.random.default_rng(99)))
w_je = np.einsum('ei,jir->jre', ce, W)                     # J x R x NE
n2 = (np.abs(w_je) ** 2).sum(axis=1)                       # J x NE  (= |s_je|^2)
WN = np.ascontiguousarray((w_je.conj() / np.sqrt(n2)[:, None]).astype(np.complex64))
lw = 1.5 * np.log(n2) + np.log(wj)[:, None]; lw -= logsumexp(lw); LW = lw.astype(np.float32)
QH = np.ascontiguousarray(Q.reshape(J * R, K).conj().T.astype(np.complex64))
# g(r) = log int p(A) I0(A r) exp(-A^2/2) dA, p(A) = 3 a_min^3 A^-4
Ag = np.linspace(A_MIN, 60, 4000); rg = np.linspace(0, 40, 8001)
lnint = (np.log(3 * A_MIN ** 3) - 4 * np.log(Ag)[None] - Ag[None] ** 2 / 2 + np.log(i0e(np.outer(rg, Ag))) + np.outer(rg, Ag))
GT = (logsumexp(lnint, axis=1) + np.log(Ag[1] - Ag[0])).astype(np.float32); INV = np.float32(1 / (rg[1] - rg[0]))
log('library J', J, 'r', R, 'n_e', NE, 'weights min/max', wj.min(), wj.max())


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


U1H = np.ascontiguousarray(Q[:, 0].conj().T.astype(np.complex64))      # dominant direction per point (K x J)
SIM = np.abs(Q[:, 0] @ Q[:, 0].conj().T)                                # dominant-direction similarity (J x J)
NB = np.argsort(-SIM, axis=1)                                           # neighbours (self first)
MLOC = [8, 16, 32, 64, 128]
if SUB:
    import p5sub
    PSUB = p5sub.get_P(IB, K, 16, 5)


def stats_from_Z(Zt, keep_L=False):
    """Zt (T, K) -> dict: mlr (T,), gate (T, len(KG)), x1 (T,) max_j |<z,u_j>|^2, j1 (T,), local (T, len(MLOC)) [, L (T, J)].
    With PREGATE (noise only), mlr/local are computed only where E5 > E5_PRE or x1 is in the top DIR_PRE fraction
    (-inf elsewhere); 'pre' marks the computed samples."""
    T = len(Zt)
    out = {'mlr': np.full(T, -np.inf, np.float32), 'x1': np.empty(T, np.float32), 'j1': np.empty(T, np.int16),
           'local': np.full((T, len(MLOC)), -np.inf, np.float32), 'maxj': np.full(T, -np.inf, np.float32),
           'locr': np.full((T, len(MLOC)), -np.inf, np.float32)}   # local around argmax_j ||Q_j^H z||^2 (rank-r locator)
    for c in range(0, T, 8192):
        Zc = Zt[c:c + 8192]; n = len(Zc)
        x1 = np.abs(Zc @ U1H) ** 2; j1 = x1.argmax(axis=1)
        out['x1'][c:c + n] = x1[np.arange(n), j1]; out['j1'][c:c + n] = j1
    cs = np.cumsum(np.abs(Zt) ** 2, axis=1)
    out['gate'] = cs[:, np.array(KG) - 1].astype(np.float32)
    if SUB:
        out['sub'] = p5sub.gate(Zt, PSUB)
    if PREGATE and not keep_L:
        pre = (out['gate'][:, 0] > E5_PRE) | (out['x1'] >= np.quantile(out['x1'], 1 - DIR_PRE))
        if SUB:
            pre |= out['sub'] >= np.quantile(out['sub'], 1 - SUB_PRE)
    else:
        pre = np.ones(T, bool)
    out['pre'] = pre
    rows = np.nonzero(pre)[0]
    if keep_L:
        out['L'] = np.empty((T, J), np.float32)
    for c in range(0, len(rows), 8192):
        rr = rows[c:c + 8192]; n = len(rr)
        Y = (Zt[rr] @ QH).reshape(-1, J, R)
        Lc = np.empty((n, J), np.float32)
        jr = (np.abs(Y) ** 2).sum(axis=2).argmax(axis=1)
        mlr_kernel(np.ascontiguousarray(Y), WN, LW, GT, INV, Lc)
        out['mlr'][rr] = 2 * logsumexp(Lc, axis=1); out['maxj'][rr] = 2 * Lc.max(axis=1)   # maxj: intrinsic profile, extrinsic marginalized
        j1 = out['j1'][rr].astype(np.int64)
        for im, m in enumerate(MLOC):
            out['local'][rr, im] = 2 * logsumexp(np.take_along_axis(Lc, NB[j1, :m], axis=1), axis=1)
        for im, m in enumerate(MLOC):
            out['locr'][rr, im] = 2 * logsumexp(np.take_along_axis(Lc, NB[jr, :m], axis=1), axis=1)
        if keep_L:
            out['L'][rr] = Lc
    return out


# ---------------- production (BBH_7 coarse grids)
PBL = [tuple(int(x) for x in b.split('_')) for b in _os.environ.get('PBANKS', '7_0,7_1').split(',')]
PB = [] if NOPROD else [(pf.prod_filters(*b), fw.load_bank(*b)) for b in PBL]
# per-template astrophysical prior (p4_prior.py): PV[name] = list (per bank) of log prior per template
PVK = {'pmm': 'logpi_nf0', 'pmd': 'logd_nf0', 'pmh': 'logpi_hist'}
PRI = [np.load(f'{pfw.PPROJ}/cache/prior_BBH_{b[0]}_{b[1]}.npz') for b in PBL] if pfw.POP else None


def prod_from_Z3(Z3, bank, ib_=None, s0=0):
    """Z3 (ntemp, 3, T) for templates s0.. of bank ib_ -> P6, {pm: no prior, pmm/pmd/pmh: with prior variants}"""
    x6 = (np.abs(Z3) ** 2).sum(axis=1)
    p6 = x6.max(axis=0); out = {k: np.full(Z3.shape[2], -np.inf) for k in (['pm'] + (list(PVK) if PRI else []))}
    jj, tt = np.nonzero(x6 > THETA_PROD)
    if len(jj):
        sc = bank.marginalized_HM_scores(np.asarray(Z3[jj, :, tt], np.complex128), input_Z=True, marginalized=True)
        np.maximum.at(out['pm'], tt, sc)
        if PRI:
            for k, v in PVK.items():
                np.maximum.at(out[k], tt, sc + 2 * PRI[ib_][v][s0 + jj])
    return p6, out


def merge(acc, new):
    for k, v in new.items():
        np.maximum(acc[k], v, out=acc[k])


def ifft_rows(n_fd, F):
    X = np.zeros((len(F), N), np.complex64); X[:, i0:i1] = n_fd[None] * F.conj()
    return sfft.ifft(X, axis=1, workers=16, overwrite_x=True) * N


if MODE == 'maxj':   # noise, SVD statistic only (no production): full MLR and its intrinsic-profile variant per sample
    for iseg in range(START, START + COUNT):
        path = f'{OUT}/maxj_seg{iseg}.npz'
        if os.path.exists(path):
            continue
        rng = np.random.default_rng(5000 + iseg)
        n_fd = (rng.standard_normal(L) + 1j * rng.standard_normal(L)).astype(np.complex64)
        st = stats_from_Z(np.ascontiguousarray(ifft_rows(n_fd, BK).T))
        np.savez(path, mlr=st['mlr'], maxj=st['maxj'], pre=st['pre'], locr=st['locr'])
        log('maxj segment', iseg)
elif MODE == 'injsvd':   # injections, SVD statistic only (no production): same signals/noise as 'inj'
    tests = {'P': (4000, 22, True), 'Z': (4000, 22, 'Z'), 'A': (4000, 23, False)}[TAG]
    H, sh, rh, eh = pfw.cached_signals(IB, 'test', *tests)
    rng = np.random.default_rng(7); n = len(H)
    u = rng.uniform(size=n); rho = 1 / (1 / 4.0 - u * (1 / 4.0 - 1 / 40.0))
    tau0 = rng.uniform(0, fw.DT, n)
    Mw = 40; tm = np.arange(-Mw, Mw + 1) * fw.DT
    E = np.exp(2j * np.pi * np.outer(tm, f)).astype(np.complex64)
    sel = list(range(START, min(START + COUNT, n))); acc = {}
    for k, i in enumerate(sel):
        rng_i = np.random.default_rng(10 ** 6 + i)
        n_fd = (rng_i.standard_normal(L) + 1j * rng_i.standard_normal(L)).astype(np.complex64)
        d = rho[i] * H[i] * np.exp(-2j * np.pi * f * tau0[i]).astype(np.complex64) + n_fd
        st = stats_from_Z(np.ascontiguousarray((E * d[None]) @ BK.conj().T), keep_L=True)
        for kk in ['mlr', 'locr', 'local', 'maxj']:
            acc.setdefault(kk, []).append(st[kk])
    np.savez(f'{OUT}/injsvd_{START}.npz', idx=np.array(sel), **{kk: np.stack(v) for kk, v in acc.items()})
elif MODE == 'noise':
    for iseg in range(START, START + COUNT):
        path = f'{OUT}/noise_seg{iseg}.npz'
        if os.path.exists(path):
            continue
        t0 = time.time()
        rng = np.random.default_rng(5000 + iseg)
        n_fd = (rng.standard_normal(L) + 1j * rng.standard_normal(L)).astype(np.complex64)
        Zt = np.ascontiguousarray(ifft_rows(n_fd, BK).T)
        st = stats_from_Z(Zt); del Zt
        t1 = time.time()
        p6 = np.zeros(N); pmv = None
        for ib_, (P, bank) in enumerate(PB):
            for s in range(0, len(P), 32):
                Z3 = ifft_rows(n_fd, P[s:s + 32].reshape(-1, L)).reshape(-1, 3, N)
                a6, am = prod_from_Z3(Z3, bank, ib_, s); np.maximum(p6, a6, out=p6)
                if pmv is None: pmv = am
                else: merge(pmv, am)
        np.savez(path, pre=st['pre'], mlr=st['mlr'], gate=st['gate'].astype(np.float16), x1=st['x1'], j1=st['j1'], local=st['local'],
                 p6=p6.astype(np.float32), **({'sub': st['sub']} if SUB else {}), **{k: v.astype(np.float32) for k, v in (pmv or {}).items()})
        log('segment', iseg, f'msl {t1-t0:.0f}s prod {time.time()-t1:.0f}s', 'max MLR', st['mlr'].max(), 'max PM', {k: round(float(v.max()), 2) for k, v in (pmv or {}).items()})
else:
    tests = {'P': (4000, 22, True), 'Z': (4000, 22, 'Z'), 'A': (4000, 23, False)}[TAG]
    if TESTF:
        _zt = np.load(TESTF); H, sh = _zt['W'], _zt['sigma']
    else:
        H, sh, rh, eh = pfw.cached_signals(IB, 'test', *tests)
    rng = np.random.default_rng(7); n = len(H)
    u = rng.uniform(size=n); rho = 1 / (1 / 4.0 - u * (1 / 4.0 - 1 / 40.0)); wimp = rho ** -2
    tau0 = rng.uniform(0, fw.DT, n)
    Mw = 40; tm = np.arange(-Mw, Mw + 1) * fw.DT
    E = np.exp(2j * np.pi * np.outer(tm, f)).astype(np.complex64)
    sel = range(START, min(START + COUNT, n))
    T_ = 2 * Mw + 1
    MLR = np.zeros((len(sel), T_), np.float32); GATE = np.zeros((len(sel), T_, len(KG)), np.float32)
    X1 = np.zeros((len(sel), T_), np.float32); J1 = np.zeros((len(sel), T_), np.int16); LL = np.zeros((len(sel), T_, J), np.float16)
    P6 = np.zeros((len(sel), 2 * Mw + 1), np.float32); PMV = {}; SG = np.zeros((len(sel), 2 * Mw + 1), np.float32)
    for k, i in enumerate(sel):
        rng_i = np.random.default_rng(10 ** 6 + i)
        n_fd = (rng_i.standard_normal(L) + 1j * rng_i.standard_normal(L)).astype(np.complex64)
        d = rho[i] * H[i] * np.exp(-2j * np.pi * f * tau0[i]).astype(np.complex64) + n_fd
        Dm = E * d[None]
        st = stats_from_Z(np.ascontiguousarray(Dm @ BK.conj().T), keep_L=True)
        MLR[k], GATE[k], X1[k], J1[k], LL[k] = st['mlr'], st['gate'], st['x1'], st['j1'], st['L']
        if SUB:
            SG[k] = st['sub']
        p6 = np.zeros(2 * Mw + 1); pmv = None
        for ib_, (P, bank) in enumerate(PB):
            Z3 = (Dm @ P.reshape(-1, L).conj().T).T.reshape(-1, 3, 2 * Mw + 1)
            a6, am = prod_from_Z3(Z3, bank, ib_, 0); np.maximum(p6, a6, out=p6)
            if pmv is None: pmv = am
            else: merge(pmv, am)
        P6[k] = p6
        for kk, v in (pmv or {}).items():
            PMV.setdefault(kk, np.zeros((len(sel), 2 * Mw + 1), np.float32))[k] = v
        if k % 200 == 0:
            log('inj', i, 'rho', round(rho[i], 2), 'MLR', MLR[k].max(), 'PM', {kk: round(float(v[k].max()), 2) for kk, v in PMV.items()})
    np.savez(f'{OUT}/inj_{START}.npz', idx=np.array(list(sel)), mlr=MLR, gate=GATE, x1=X1, j1=J1, L=LL, p6=P6, rho=rho[list(sel)],
             wimp=wimp[list(sel)], sigma=sh[list(sel)], **({'sub': SG} if SUB else {}), **PMV)
log('done')
