"""NE6: harness for the eccentric NSBH library (Mc 2.4 patch, SEOBNRv5EHM, e20 ~ U(0, 0.2), mean anomaly a library
dimension) vs the aligned-spin (2,2)-only bank (n4 / n10, 7187 templates), single detector, Gaussian noise.
Library side (ne2 eccentric basis, K = 400; library = ne3 placement on the pools SEEDS): two-stage statistic as n28
'old' (cut b8 = max energy in 24 five-dim subspaces [16 k-subspaces of the training coefficients + 8 fitted to the 10%
worst captured], threshold at p = 3e-3 from white Gaussian samples; full rank-1 locator argmax_j |<z, u1_j>|^2; LOCAL
marginalization over the m = 32 nearest points with NE = 256 extrinsic draws, rho^-4 amplitude prior, Voronoi weights of
the ne2 training signals floored at 0.5), power chi^2 at the triggers as n17 / n28 (NC = 20 candidates among the 32
local points; NTOP = 40 largest bins per noise segment).
Bank side: noise background (+chi^2) reused from n10 / n17 (same noise seeds 5000 + iseg); on the eccentric injections:
max over templates and the +-40-sample window by direct GEMM (n10), chi^2 at the best shift (n17 bank_rw).
Injections: ne2 'sig' strains (seeds 81, 82; 4000), rho in [4, 40] with density ~ rho^-2 and tau0 from rng 7, noise
rng(10**6 + i) (= the circular harness), weight sigma^3 rho^-2.
Modes: setup | noise S C | inj S C | bank S C | analyze
Two-level locator (as n28 'newh<T>'): mode 'cells' builds G = 250 cells of the library (n27 subspace k-means, rank-RC = 32
cell subspaces) -> <OUT>/cells_G250_RC32.npz; env HIER=T (e.g. 32) then restricts the locator argmax to the members of the
T cells with the largest ||P_c z||^2, and noise / inj / analyze read and write <OUT>/h<T>/ (setup shared).
Usage: FLOW=20 MC0=2.4 MCW=0.02 [SEEDS=21,22] [HIER=32] python ne6_harness_ecc.py MODE [S C]"""
import os, sys, glob, json, time
import numpy as np
import numba
import scipy.fft as sfft
from scipy.special import i0e, logsumexp
sys.path.insert(0, '@RUNS@/precessing/scripts')
import pmsl  # noqa: E402
import nfw  # noqa: E402
fw = nfw.fw
MODE = sys.argv[1]; S0 = int(sys.argv[2]) if len(sys.argv) > 2 else 0; CNT = int(sys.argv[3]) if len(sys.argv) > 3 else 1
SEEDS = os.environ.get('SEEDS', '21,22'); K, R, E_MAX = 400, 8, 0.2
NE, A_MIN, M, NC, PB, BIN, NTOP, Mw, P_GATE = 256, 4.0, 32, 20, 16, 256, 40, 40, 3e-3
TAG = f'{nfw.tag()}_e{E_MAX}'
LIBF = f'{nfw.NPROJ}/results/ne3_{TAG}_r{R}_th0.95_s{SEEDS.replace(",", "-")}.npz'
C17 = f'{nfw.NPROJ}/results/n5_{nfw.tag()}_P_n48000_K250_no48_r8_th0.95c/chi2'
OUT = f'{nfw.NPROJ}/results/ne6_{TAG}_s{SEEDS.replace(",", "-")}'; os.makedirs(OUT, exist_ok=True)
OB = f'{nfw.NPROJ}/results/ne6_{TAG}_bank'; os.makedirs(OB, exist_ok=True)      # bank on the injections (library independent)
N = nfw.FFTSIZE; L = len(nfw.F); i0, i1 = nfw.I0, nfw.I1; Tseg = N * nfw.DT
T0 = time.time()
def log(*a):
    print(f'[{time.time()-T0:7.0f}s]', *a, flush=True)


def vshift(n_fd, t):
    return n_fd * np.exp(2j * np.pi * (i0 + np.arange(L)) * (t / N)).astype(np.complex64)


def g_of(c):
    return np.where(c <= 1, 1.0, ((1 + c ** 3) / 2) ** (-1 / 6))


def chi_rw(x, Ts):
    z2, cr = np.empty(len(Ts)), np.empty(len(Ts))
    for a, T in enumerate(Ts):
        c = np.cumsum(np.abs(T) ** 2); c /= c[-1]; e = np.searchsorted(c, np.arange(1, PB) / PB)
        zb = np.add.reduceat(x * T.conj(), np.r_[0, e]); zz = zb.sum()
        z2[a] = abs(zz) ** 2; cr[a] = PB * np.sum(np.abs(zb - zz / PB) ** 2) / (2 * PB - 2)
    return z2, cr


def inj_setup():
    Xs, sg, rows = [], [], []
    for s in (81, 82):
        z = np.load(f'{nfw.NPROJ}/cache/ecc_sig_{TAG}_n2000_s{s}.npz'); Xs.append(z['X']); sg.append(z['sigma']); rows.append(z['rows'])
    H = np.concatenate(Xs); sg = np.concatenate(sg); rows = np.concatenate(rows); n = len(H)
    rng = np.random.default_rng(7); u = rng.uniform(size=n); rho = 1 / (1 / 4.0 - u * (1 / 4.0 - 1 / 40.0)); tau0 = rng.uniform(0, nfw.DT, n)
    E = np.exp(2j * np.pi * np.outer(np.arange(-Mw, Mw + 1) * nfw.DT, nfw.F)).astype(np.complex64)
    def data(i):
        r = np.random.default_rng(10 ** 6 + i); n_fd = (r.standard_normal(L) + 1j * r.standard_normal(L)).astype(np.complex64)
        return rho[i] * H[i] * np.exp(-2j * np.pi * nfw.F * tau0[i]).astype(np.complex64) + n_fd
    return data, E, n, sg, rows, rho


if MODE == 'bank':
    # (2,2)-only bank on the eccentric injections: max over templates and shifts (n10), chi^2 at the best (n17)
    src, b = nfw.a22_bank(); WC = np.asarray(src[b]).astype(np.complex64, copy=False)
    for c0 in range(0, len(WC), 1000):
        blk = WC[c0:c0 + 1000]; blk /= np.sqrt((blk.real ** 2 + blk.imag ** 2).sum(1))[:, None]; np.conjugate(blk, out=blk)
    WT = WC.T; log('bank', WC.shape)                                   # transposed view (no 7 GB copy)
    data, E, n, _, _, _ = inj_setup(); out = []
    for i in range(S0, min(S0 + CNT, n)):
        d = data(i); P = np.abs((E * d[None]) @ WT) ** 2; t = int(P.max(1).argmax()); x = E[t] * d
        Z = P[t]; top = np.argsort(Z)[::-1][:NC]; z2, cr = chi_rw(x, WC[top].conj())
        out.append((i, float(P.max()), float(np.max(z2 * g_of(cr) ** 2)), float(cr[z2.argmax()]), float(z2.max())))
        if (i - S0) % 100 == 0:
            log('bank inj', i, round(out[-1][1], 1), round(out[-1][2], 1))
    np.savez(f'{OB}/bank_inj{S0}.npz', bank=np.array(out)); log('bank inj done', S0); sys.exit(0)

# ---------------- library ----------------
zl = np.load(LIBF); lib = zl['lib']
PSUF = {'': '', 'e': '_elo0.1', 'c': '_elo0.1_c1m0.4', 'q': '_elo0.05_qm0.2', 'h': '_elo0.12'}   # pool tokens: '23' base pool, '31e' e in [0.1, 0.2], '33c' + |chi1z| > 0.4
def pool_file(tok):
    s = tok.rstrip('ecqh'); return f'{nfw.NPROJ}/cache/ecc_pool_{TAG}{PSUF[tok[len(s):]]}_n6000_K{K}_s{s}.npz'
Ms = [np.load(pool_file(s))['M'] for s in SEEDS.split(',')]
cum = np.cumsum([0] + [len(m) for m in Ms]); Q = np.zeros((len(lib), R, K), np.complex64); W = np.zeros((len(lib), 42, R), np.complex128)
for a0 in range(0, len(lib), 1000):
    jj = lib[a0:a0 + 1000]; Mb = np.stack([Ms[np.searchsorted(cum, j, 'right') - 1][j - cum[np.searchsorted(cum, j, 'right') - 1]] for j in jj])
    q_, w_, _ = pmsl.compress(Mb.astype(np.complex128), R); Q[a0:a0 + len(jj)] = q_; W[a0:a0 + len(jj)] = w_
del Ms; J = len(Q); log('library', J, 'from', LIBF.split('/')[-1])
BK = np.ascontiguousarray(np.load(f'{nfw.NPROJ}/cache/ecc_basis_{TAG}_K{K}.npz')['B']); BKC = np.ascontiguousarray(BK.conj())
U1 = np.ascontiguousarray(Q[:, 0]); U1H = np.ascontiguousarray(U1.conj().T)


def gval(Z, P):
    C, d, _ = P.shape; PH = np.ascontiguousarray(P.reshape(-1, K).conj().T); out = np.empty(len(Z), np.float32)
    for s in range(0, len(Z), 16384):
        y = np.abs(Z[s:s + 16384] @ PH) ** 2; out[s:s + 16384] = y.reshape(-1, C, d).sum(-1).max(-1)
    return out


SETUP = f'{OUT}/setup.npz'; HIER = int(os.environ.get('HIER', 0)); G_CELLS, RC = 250, 32; CELLF = f'{OUT}/cells_G{G_CELLS}_RC{RC}.npz'
OUTR = f'{OUT}/h{HIER}' if HIER else OUT; os.makedirs(OUTR, exist_ok=True)
if MODE == 'cells':   # as n28 setup: random start + 3 subspace k-means iterations (rng G_CELLS)
    QF = Q.reshape(J * R, K); rg = np.random.default_rng(G_CELLS); lab = rg.integers(0, G_CELLS, J)
    cen = rg.choice(J, G_CELLS, replace=False); lab[cen] = np.arange(G_CELLS)
    for it in range(4):
        P = np.zeros((G_CELLS, RC, K), np.complex64)
        for g in range(G_CELLS):
            mm = np.nonzero(lab == g)[0]
            if len(mm) == 0:
                mm = rg.integers(0, J, 1)
            X = Q[mm].reshape(-1, K)
            if len(X) > 4 * RC * 8:
                X = X[rg.choice(len(X), 4 * RC * 8, replace=False)]
            _, _, vh = np.linalg.svd(X, full_matrices=False); k_ = min(RC, len(vh)); P[g, :k_] = vh[:k_]
        if it == 3:
            break
        PH = np.ascontiguousarray(P.reshape(-1, K).conj().T); en = np.zeros((J, G_CELLS), np.float32)
        for j0 in range(0, J, 256):
            en[j0:j0 + 256] = (np.abs((QF[j0 * R:(j0 + 256) * R] @ PH).reshape(-1, R, G_CELLS, RC)) ** 2).sum(axis=(1, 3))
        lab = en.argmax(1); log('cells iter', it, 'median captured', float(np.median(en.max(1) / R)))
    np.savez(CELLF, cell_P=P, cell_lab=lab); log('cells done; members per cell median', float(np.median(np.bincount(lab, minlength=G_CELLS)))); sys.exit(0)
if MODE == 'setup':
    from p5sub import ksubspaces
    zt = np.load(f'{nfw.NPROJ}/cache/ecc_train_{TAG}_n3000.npz'); Vt = (zt['X'] @ BK.conj().T).astype(np.complex64); del zt
    Vt /= np.linalg.norm(Vt, axis=1, keepdims=True)
    QH = np.ascontiguousarray(Q.reshape(J * R, K).conj().T); arg = np.empty(len(Vt), int)
    for c0 in range(0, len(Vt), 250):
        x = (np.abs(Vt[c0:c0 + 250] @ QH) ** 2).reshape(-1, J, R).sum(axis=2); arg[c0:c0 + 250] = x.argmax(axis=1)
    wj = np.maximum(np.bincount(arg, minlength=J).astype(float), 0.5); wj /= wj.sum()
    NB = np.empty((J, M), np.int32)
    for c0 in range(0, J, 1024):
        S = np.abs(U1[c0:c0 + 1024] @ U1H); p = np.argpartition(-S, M, axis=1)[:, :M]
        NB[c0:c0 + 1024] = np.take_along_axis(p, np.argsort(-np.take_along_axis(S, p, 1), 1), 1)
    log('weights / neighbours; self-first', float(np.mean(NB[:, 0] == np.arange(J))))
    P16 = ksubspaces(Vt, 16, 5, seed=0); cc = (np.abs(np.einsum('nk,crk->ncr', Vt, P16.conj())) ** 2).sum(2).max(1)
    PBG = np.concatenate([P16, ksubspaces(Vt[cc <= np.quantile(cc, 0.1)], 8, 5, seed=1)])
    cap = gval(Vt, PBG); log('gate capture of training signals: median', float(np.median(cap)), 'q10', float(np.quantile(cap, 0.1)))
    rn = np.random.default_rng(4)
    g = np.concatenate([gval((rn.standard_normal((100000, K)) + 1j * rn.standard_normal((100000, K))).astype(np.complex64), PBG) for _ in range(20)])
    th = float(np.quantile(g, 1 - P_GATE)); log('gate threshold at p', P_GATE, th)
    np.savez(SETUP, wj=wj, NB=NB, PB=PBG, th=th, cap=cap); log('setup done'); sys.exit(0)

S_ = np.load(SETUP); NBV = S_['NB']; PBG = S_['PB']; TH = float(S_['th']); PBH = np.ascontiguousarray(PBG.reshape(-1, K).conj().T)
ce = pmsl.ext_coeffs(fw.draw_extrinsic(NE, np.random.default_rng(99)))
w_je = np.einsum('ei,jir->jre', ce, W); n2 = (np.abs(w_je) ** 2).sum(axis=1)
WN = np.ascontiguousarray((w_je.conj() / np.sqrt(n2)[:, None]).astype(np.complex64)); del w_je, W
LW = 1.5 * np.log(n2) + np.log(S_['wj'])[:, None]; LW = (LW - logsumexp(LW)).astype(np.float32)
Ag = np.linspace(A_MIN, 60, 4000); rg_ = np.linspace(0, 40, 8001)
lnint = (np.log(3 * A_MIN ** 3) - 4 * np.log(Ag)[None] - Ag[None] ** 2 / 2 + np.log(i0e(np.outer(rg_, Ag))) + np.outer(rg_, Ag))
GT = (logsumexp(lnint, axis=1) + np.log(Ag[1] - Ag[0])).astype(np.float32); INV = np.float32(1 / (rg_[1] - rg_[0]))


@numba.njit(parallel=True, fastmath=True, cache=True)
def loc_kernel(Y, WN, LW, NBs, gt, inv, out):
    n, Mm, R = Y.shape; NE = WN.shape[2]; ng = len(gt)
    for t in numba.prange(n):
        for a in range(Mm):
            j = NBs[t, a]; vmax = np.float32(-1e30); s = np.float32(0.)
            for e in range(NE):
                re = np.float32(0.); im = np.float32(0.)
                for k in range(R):
                    x = Y[t, a, k]; b = WN[j, k, e]
                    re += x.real * b.real - x.imag * b.imag
                    im += x.real * b.imag + x.imag * b.real
                xx = np.sqrt(re * re + im * im) * inv
                ix = int(xx)
                if ix > ng - 1:
                    ix = ng - 1
                v = gt[ix] + LW[j, e]
                if v > vmax:
                    s = s * np.exp(vmax - v) + np.float32(1.); vmax = v
                else:
                    s += np.exp(v - vmax)
            out[t, a] = vmax + np.log(s)


if HIER:
    _c = np.load(CELLF); CPH = np.ascontiguousarray(_c['cell_P'].reshape(-1, K).conj().T); CMEM = [np.nonzero(_c['cell_lab'] == g)[0] for g in range(G_CELLS)]


def locate(Zp):
    out = np.empty(len(Zp), np.int64)
    for c0 in range(0, len(Zp), 512):
        A = np.abs(Zp[c0:c0 + 512] @ U1H) ** 2
        if not HIER:
            out[c0:c0 + 512] = A.argmax(1); continue
        Ec = (np.abs(Zp[c0:c0 + 512] @ CPH) ** 2).reshape(len(A), G_CELLS, RC).sum(2); order = np.argsort(-Ec, axis=1)[:, :HIER]
        for a in range(len(A)):
            mem = np.concatenate([CMEM[g] for g in order[a]]); out[c0 + a] = mem[A[a, mem].argmax()]
    return out


def local_stat(Zp, j1):
    NBs = NBV[j1]; res = np.empty(len(Zp), np.float32)
    for c0 in range(0, len(Zp), 256):
        Zc = Zp[c0:c0 + 256]; nb = NBs[c0:c0 + 256]
        Y = np.ascontiguousarray(np.einsum('nk,nark->nar', Zc, Q[nb].conj()))
        o = np.empty((len(Zc), M), np.float32); loc_kernel(Y, WN, LW, nb, GT, INV, o); res[c0:c0 + len(Zc)] = 2 * logsumexp(o, 1)
    return res


def lib_rw(x, j1):
    zt = BKC @ x; nb = NBV[j1]
    Y = np.einsum('k,ark->ar', zt, Q[nb].conj()); ov = np.abs(np.einsum('ar,are->ae', Y, WN[nb]))
    top = np.argsort(ov.ravel())[::-1][:NC]; aa, ee = np.divmod(top, NE); jj = nb[aa]
    cK = np.einsum('crk,cr->ck', Q[jj].conj(), WN[jj, :, ee]); Ts = cK.conj() @ BK; Ts /= np.linalg.norm(Ts, axis=1, keepdims=True)
    z2, cr = chi_rw(x, Ts); return float(z2.max()), float(np.max(z2 * g_of(cr) ** 2)), float(cr[z2.argmax()])


def ifft_rows(n_fd):
    Zt = np.empty((N, K), np.complex64)
    for k0 in range(0, K, 64):
        X = np.zeros((min(64, K - k0), N), np.complex64); X[:, i0:i1] = n_fd[None] * BK[k0:k0 + 64].conj()
        Zt[:, k0:k0 + 64] = (sfft.ifft(X, axis=1, workers=int(os.environ.get('FFTW', 8)), overwrite_x=True) * N).T
    return Zt


if MODE == 'noise':
    for iseg in range(S0, S0 + CNT):
        path = f'{OUTR}/noise{iseg}.npz'
        if os.path.exists(path):
            continue
        rng = np.random.default_rng(5000 + iseg)
        n_fd = (rng.standard_normal(L) + 1j * rng.standard_normal(L)).astype(np.complex64)
        Zt = ifft_rows(n_fd); g = gval(Zt, PBG); idx = np.nonzero(g >= TH)[0]; Zp = np.ascontiguousarray(Zt[idx]); del Zt
        j1 = locate(Zp); v = local_stat(Zp, j1)
        a = np.full(N, -np.inf, np.float32); a[idx] = v; a = a.reshape(-1, BIN)
        V = a.max(1); A = a.argmax(1) + np.arange(a.shape[0]) * BIN
        top = np.argsort(V)[::-1][:NTOP]; top = top[np.isfinite(V[top])]; pos = {int(t): k for k, t in enumerate(idx)}; o = []
        for b_ in top:
            t = int(A[b_]); o.append((b_, *lib_rw(vshift(n_fd, t), int(j1[pos[t]]))))
        np.savez(path + '.tmp.npz', V=V, chi=np.array(o).reshape(-1, 4), npass=len(idx)); os.replace(path + '.tmp.npz', path)
        log('segment', iseg, 'passing frac', round(len(idx) / N, 5), 'max', round(float(V.max()), 2))
elif MODE == 'inj':
    data, E, n, _, _, _ = inj_setup(); acc = {k: [] for k in ('idx', 'g', 'v', 'chi')}
    for i in range(S0, min(S0 + CNT, n)):
        d = data(i); Zt = np.ascontiguousarray((E * d[None]) @ BKC.T); g = gval(Zt, PBG); j1 = locate(Zt); v = local_stat(Zt, j1)
        vv = np.where(g >= TH, v, -np.inf); acc['idx'].append(i); acc['g'].append(g.max()); acc['v'].append(v.max())
        if np.isfinite(vv.max()):
            t = int(vv.argmax()); acc['chi'].append((float(vv.max()), *lib_rw(E[t] * d, int(j1[t]))))
        else:
            acc['chi'].append((-np.inf, 0., 0., 1.))
        if (i - S0) % 100 == 0:
            log('inj', i, round(float(v.max()), 2), round(float(g.max()), 1))
    np.savez(f'{OUTR}/inj{S0}.npz', **{k: np.array(v) for k, v in acc.items()}); log('inj done', S0)
elif MODE == 'analyze':
    FARS = [1e-2, 3e-3, 1e-3]
    segs = sorted(glob.glob(f'{OUTR}/noise[0-9]*.npz'), key=lambda f: int(f.split('noise')[-1][:-4])); nseg = len(segs)
    iseg = np.array([int(f.split('noise')[-1][:-4]) for f in segs])
    V = np.stack([np.load(f)['V'] for f in segs]); Vc = V.copy()
    for i, f in enumerate(segs):
        c = np.load(f)['chi']
        if len(c):
            bb = c[:, 0].astype(int); Vc[i, bb] = V[i, bb] - np.maximum(0, c[:, 1] - c[:, 2])
    TR = np.load(f'{C17}/trig.npz'); Vb = TR['bank_V'][iseg].copy(); Vbc = Vb.copy()
    for i, s in enumerate(iseg):
        r = np.load(f'{C17}/bank_noise{s}.npz')['bank']
        if len(r):
            Vbc[i, r[:, 0].astype(int)] = r[:, 2]
    NBv = {'lib': V, 'lib+chi2': Vc, 'bank': Vb, 'bank+chi2': Vbc}
    injf = sorted(glob.glob(f'{OUTR}/inj[0-9]*.npz')); I = {k: np.concatenate([np.load(f)[k] for f in injf]) for k in ('idx', 'v', 'chi')}
    o = np.argsort(I['idx']); I = {k: v[o] for k, v in I.items()}; II = I['idx']
    rb = np.concatenate([np.load(f)['bank'] for f in glob.glob(f'{OB}/bank_inj*.npz')]); rb = rb[np.argsort(rb[:, 0])]
    pos = {int(x): k for k, x in enumerate(rb[:, 0])}; keep = np.array([int(x) in pos for x in II]); II = II[keep]
    I = {k: v[keep] for k, v in I.items()}; rb = rb[[pos[int(x)] for x in II]]; ni = len(II)
    c = I['chi']; lv = c[:, 0]
    DIv = {'lib': lv, 'lib+chi2': np.where(np.isfinite(lv), lv - np.maximum(0, c[:, 1] - c[:, 2]), lv), 'bank': rb[:, 1], 'bank+chi2': rb[:, 2]}
    _, _, _, sg, rows, rho = inj_setup(); w0 = (sg ** 3 * rho ** -2)[II]; e = rows[II, 4]
    SPL = {'all': np.ones(ni, bool), 'e>0.1': e > 0.1, 'e<0.05': e < 0.05}
    def vt(nb, det, w):
        s = np.sort(nb.ravel())[::-1]; return np.array([np.sum(w * (det > s[int(f * nb.shape[0] * Tseg)])) for f in FARS])
    PAIRS = [('lib+chi2', 'bank+chi2'), ('lib', 'bank'), ('bank+chi2', 'bank')]
    rng = np.random.default_rng(0); res = dict(tag=TAG, J=J, noise_s=nseg * Tseg, ninj=ni, FARS=FARS, splits={})
    print(f'{nseg} segments ({nseg * Tseg:.0f} s), {ni} injections, J {J}')
    for lab, m in SPL.items():
        wm = w0 * m; res['splits'][lab] = {}
        print(f'-- {lab}: {m.sum()} injections, {wm.sum() / w0.sum():.3f} of the weight; VT ratio at FAR {FARS}')
        for a_, b_ in PAIRS:
            pt = vt(NBv[a_], DIv[a_], wm) / vt(NBv[b_], DIv[b_], wm); bs = []
            for _ in range(200):
                si = rng.integers(0, nseg, nseg); ii = rng.integers(0, ni, ni); w = np.bincount(ii, minlength=ni) * wm
                bs.append(vt(NBv[a_][si], DIv[a_], w) / vt(NBv[b_][si], DIv[b_], w))
            bs = np.array(bs); res['splits'][lab][f'{a_} / {b_}'] = dict(point=pt.tolist(), std=bs.std(0).tolist())
            print(f'   {a_ + " / " + b_:24s} ' + ' '.join(f'{x:.3f}' for x in pt) + '   +- ' + ' '.join(f'{x:.3f}' for x in bs.std(0)))
    json.dump(res, open(f'{OUTR}/vt.json', 'w'), indent=1)
