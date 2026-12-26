"""N28: lean harness for the frozen two-stage statistic (gate b8 at p = 3e-3 -> locator -> LOCAL marginalization over the
m = 32 neighbours) for several library / locator variants on the SAME noise and injections as n5 / n10 / n17, with the
n17 power chi^2 at each scheme's triggers. No full statistic over all J (that is what made n5 expensive).
Variants (all with the n5 statistic: NE = 256 draws rng 99, rho^-4 amplitude prior, Voronoi weights w_j of the 8000
training signals floored at 0.5, LOCAL over the 32 nearest points by |<u1_j, u1_k>|):
  old    : n3 library (J 36650), full locator (argmax_j |<z, u1_j>|^2)            -> control, = n5/n14 'b8 3e-3 -> LOCAL32'
  new    : n3 + n23 tgt2 corner points (J 59845), full locator
  newh8  : same library, two-level locator: cells (n27 subspace k-means, G 250, RC 32), top 8 cells by ||P_c z||^2,
           argmax over their members
  newh32 : same, top 32 cells
chi^2 (as n17): candidates = the NC = 20 best (point, draw) templates among the 32 local points; penalty
max(0, |z_best|^2 - rhohat^2) subtracted from the statistic. Noise: chi^2 on the NTOP = 40 largest bins per segment per
scheme (0.31 / s, above the FAR 0.1 / s pre-threshold of n17). Bank (+chi^2) from n17 (same noise seeds, injections).
Modes: setup | noise S C | inj S C | analyze
Usage: FLOW=20 MC0=4.0 MCW=0.02 THETA=0.95 python n28_harness_hier.py MODE [S C]"""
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
NP, K, R, THETA, KIND = 48000, 400, 8, os.environ.get('THETA', '0.95'), 'P'
NE, A_MIN, M, NC, PB, BIN, NTOP, Mw = 256, 4.0, 32, 20, 16, 256, 40, 40
G_CELLS, RC, TS = 250, 32, (8, 32)
PSUF = f'{nfw.tag()}_{KIND}_n{NP}_K{K}_no48'
D5 = f'{nfw.NPROJ}/results/n5_{PSUF}_r{R}_th{THETA}'; C17 = f'{D5}/chi2'; DA = f'{nfw.NPROJ}/results/n10_{nfw.tag()}_a22'
ADDF = f'{nfw.NPROJ}/results/n23_add_{PSUF}_r{R}_theta{THETA}_tgt2.npz'
OUT = f'{nfw.NPROJ}/results/n28_{PSUF}_r{R}_th{THETA}'; os.makedirs(OUT, exist_ok=True)
N = nfw.FFTSIZE; L = len(nfw.F); i0, i1 = nfw.I0, nfw.I1; Tseg = N * nfw.DT
SCH = ['old', 'new', 'newh8', 'newh32']
T0 = time.time()
def log(*a):
    print(f'[{time.time()-T0:7.0f}s]', *a, flush=True)


def qw(C, iota, phi, idx, ch=3000):
    qs, ws = [], []
    for c0 in range(0, len(idx), ch):
        q_, w_, _ = pmsl.compress(pmsl.modes_from_pool(C[idx[c0:c0 + ch]], iota, phi), R); qs.append(q_.astype(np.complex64)); ws.append(w_)
    return np.concatenate(qs), np.concatenate(ws)


z = np.load(f'{nfw.NPROJ}/cache/pool_{PSUF}.npz'); lib = np.load(f'{nfw.NPROJ}/results/n3_lib_{PSUF}_r{R}_theta{THETA}.npy')
Q, W = qw(z['C'], z['iota'], z['phi'], lib); del z; J0 = len(Q)
A_ = np.load(ADDF)
for fi, pf in enumerate(A_['files']):
    zz = np.load(str(pf)); q_, w_ = qw(zz['C'], zz['iota'], zz['phi'], A_[f'pool{fi}']); Q = np.concatenate([Q, q_]); W = np.concatenate([W, w_]); del zz
J1 = len(Q); log('library old', J0, 'new', J1)
BK = np.ascontiguousarray(np.load(f'{nfw.NPROJ}/cache/basis_{nfw.tag()}_{KIND}_n8000_k3000.npz')['B'][:K]); BKC = np.ascontiguousarray(BK.conj())
U1 = np.ascontiguousarray(Q[:, 0]); U1H = np.ascontiguousarray(U1.conj().T)
PBG = np.load(f'{nfw.NPROJ}/results/n14_PB8_{nfw.tag()}_{THETA}.npz')['PB']; PBH = np.ascontiguousarray(PBG.reshape(-1, K).conj().T)
TH_B8 = json.loads(str(np.load(f'{C17}/trig.npz')['thg']))['b8']['0.003']     # n17 empirical b8 threshold at p = 3e-3

SETUP = f'{OUT}/setup.npz'
if MODE == 'setup':
    # Voronoi weights per library view (n5 rule), local neighbours per view, cells for the two-level locator
    Wt, _, _, _ = nfw.cached_signals('train', 8000, 11, KIND)
    Vt = (Wt @ BK.conj().T).astype(np.complex64); del Wt; Vt /= np.linalg.norm(Vt, axis=1, keepdims=True)
    QH = np.ascontiguousarray(Q.reshape(J1 * R, K).conj().T)
    out = {}
    for name, J in (('old', J0), ('new', J1)):
        arg = np.empty(len(Vt), int)
        for c0 in range(0, len(Vt), 250):
            x = (np.abs(Vt[c0:c0 + 250] @ QH[:, :J * R]) ** 2).reshape(-1, J, R).sum(axis=2); arg[c0:c0 + 250] = x.argmax(axis=1)
        wj = np.bincount(arg, minlength=J).astype(float); wj = np.maximum(wj, 0.5); out[f'wj_{name}'] = wj / wj.sum()
        NB = np.empty((J, M), np.int32)
        for c0 in range(0, J, 1024):
            S = np.abs(U1[c0:min(c0 + 1024, J)] @ U1H[:, :J]); p = np.argpartition(-S, M, axis=1)[:, :M]
            NB[c0:c0 + 1024] = np.take_along_axis(p, np.argsort(-np.take_along_axis(S, p, 1), 1), 1)
        out[f'nb_{name}'] = NB; log(name, 'weights / neighbours done; self-first frac', float(np.mean(NB[:, 0] == np.arange(J))))
    # cells (as n27: random start + 3 subspace k-means iterations, rng G)
    QF = Q.reshape(J1 * R, K); rg = np.random.default_rng(G_CELLS); lab = rg.integers(0, G_CELLS, J1)
    cen = rg.choice(J1, G_CELLS, replace=False); lab[cen] = np.arange(G_CELLS)
    for it in range(4):
        P = np.zeros((G_CELLS, RC, K), np.complex64)
        for g in range(G_CELLS):
            mm = np.nonzero(lab == g)[0]
            if len(mm) == 0:
                mm = rg.integers(0, J1, 1)
            X = QF.reshape(J1, R, K)[mm].reshape(-1, K)
            if len(X) > 4 * RC * 8:
                X = X[rg.choice(len(X), 4 * RC * 8, replace=False)]
            _, _, vh = np.linalg.svd(X, full_matrices=False); k_ = min(RC, len(vh)); P[g, :k_] = vh[:k_]
        if it == 3:
            break
        PH = np.ascontiguousarray(P.reshape(-1, K).conj().T); en = np.zeros((J1, G_CELLS), np.float32)
        for j0 in range(0, J1, 256):
            en[j0:j0 + 256] = (np.abs((QF[j0 * R:(j0 + 256) * R] @ PH).reshape(-1, R, G_CELLS, RC)) ** 2).sum(axis=(1, 3))
        lab = en.argmax(1); log('cells iter', it, 'median captured', float(np.median(en.max(1) / R)))
    out['cell_P'] = P; out['cell_lab'] = lab
    np.savez(SETUP, **out); log('setup done'); sys.exit(0)

S_ = np.load(SETUP)
VIEW = {'old': J0, 'new': J1}; NBV = {v: S_[f'nb_{v}'] for v in VIEW}
CP = S_['cell_P']; CPH = np.ascontiguousarray(CP.reshape(-1, K).conj().T); CLAB = S_['cell_lab']
CMEM = [np.nonzero(CLAB == g)[0] for g in range(G_CELLS)]
ce = pmsl.ext_coeffs(fw.draw_extrinsic(NE, np.random.default_rng(99)))
w_je = np.einsum('ei,jir->jre', ce, W); n2 = (np.abs(w_je) ** 2).sum(axis=1)
WN = np.ascontiguousarray((w_je.conj() / np.sqrt(n2)[:, None]).astype(np.complex64)); del w_je
LWV = {}
for v, J in VIEW.items():
    lw = 1.5 * np.log(n2[:J]) + np.log(S_[f'wj_{v}'])[:, None]; lw -= logsumexp(lw); LWV[v] = lw.astype(np.float32)
Ag = np.linspace(A_MIN, 60, 4000); rg_ = np.linspace(0, 40, 8001)
lnint = (np.log(3 * A_MIN ** 3) - 4 * np.log(Ag)[None] - Ag[None] ** 2 / 2 + np.log(i0e(np.outer(rg_, Ag))) + np.outer(rg_, Ag))
GT = (logsumexp(lnint, axis=1) + np.log(Ag[1] - Ag[0])).astype(np.float32); INV = np.float32(1 / (rg_[1] - rg_[0]))


@numba.njit(parallel=True, fastmath=True, cache=True)
def loc_kernel(Y, WN, LW, NBs, gt, inv, out):
    """Y (n, M, R) outputs of the n samples on their M local points NBs (n, M); out (n, M) per-point log marg."""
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


def locate(Zp):
    """Zp (n, K) -> j1 per scheme (n,)."""
    n = len(Zp); out = {s: np.empty(n, np.int64) for s in SCH}
    for c0 in range(0, n, 512):
        Zc = Zp[c0:c0 + 512]; m = len(Zc)
        A = np.abs(Zc @ U1H) ** 2                                   # (m, J1)
        out['new'][c0:c0 + m] = A.argmax(1); out['old'][c0:c0 + m] = A[:, :J0].argmax(1)
        Ec = (np.abs(Zc @ CPH) ** 2).reshape(m, G_CELLS, RC).sum(2); order = np.argsort(-Ec, axis=1)
        for T in TS:
            for a in range(m):
                mem = np.concatenate([CMEM[g] for g in order[a, :T]]); out[f'newh{T}'][c0 + a] = mem[A[a, mem].argmax()]
    return out


def local_stat(Zp, j1, view):
    """2 logsumexp over the M local points of j1 (n5 'local' with m = 32)."""
    NBs = NBV[view][j1]; n = len(Zp); res = np.empty(n, np.float32)
    for c0 in range(0, n, 256):
        Zc = Zp[c0:c0 + 256]; nb = NBs[c0:c0 + 256]
        Qn = Q[nb]                                                  # (m, M, R, K)
        Y = np.ascontiguousarray(np.einsum('nk,nark->nar', Zc, Qn.conj()))
        o = np.empty((len(Zc), M), np.float32); loc_kernel(Y, WN, LWV[view], nb, GT, INV, o)
        res[c0:c0 + len(Zc)] = 2 * logsumexp(o, 1)
    return res


def g_b8(Zt):
    out = np.empty(len(Zt), np.float32)
    for s in range(0, len(Zt), 16384):
        y = np.abs(Zt[s:s + 16384] @ PBH) ** 2; out[s:s + 16384] = y.reshape(-1, PBG.shape[0], PBG.shape[1]).sum(-1).max(-1)
    return out


def g_of(c):
    return np.where(c <= 1, 1.0, ((1 + c ** 3) / 2) ** (-1 / 6))


def chi_rw(x, Ts):
    z2, cr = np.empty(len(Ts)), np.empty(len(Ts))
    for a, T in enumerate(Ts):
        c = np.cumsum(np.abs(T) ** 2); c /= c[-1]; e = np.searchsorted(c, np.arange(1, PB) / PB)
        zb = np.add.reduceat(x * T.conj(), np.r_[0, e]); zz = zb.sum()
        z2[a] = abs(zz) ** 2; cr[a] = PB * np.sum(np.abs(zb - zz / PB) ** 2) / (2 * PB - 2)
    return z2, cr


def lib_rw(x, j1, view):
    """chi^2 at a trigger: x = shifted data (L,); candidates among the M local points of j1."""
    zt = BKC @ x; nb = NBV[view][j1]
    Y = np.einsum('k,ark->ar', zt, Q[nb].conj()); ov = np.abs(np.einsum('ar,are->ae', Y, WN[nb]))
    top = np.argsort(ov.ravel())[::-1][:NC]; aa, ee = np.divmod(top, NE); jj = nb[aa]
    cK = np.einsum('crk,cr->ck', Q[jj].conj(), WN[jj, :, ee]); Ts = cK.conj() @ BK; Ts /= np.linalg.norm(Ts, axis=1, keepdims=True)
    z2, cr = chi_rw(x, Ts); return float(z2.max()), float(np.max(z2 * g_of(cr) ** 2)), float(cr[z2.argmax()])


def vshift(n_fd, t):
    return n_fd * np.exp(2j * np.pi * (i0 + np.arange(L)) * (t / N)).astype(np.complex64)


def ifft_rows(n_fd):
    Zt = np.empty((N, K), np.complex64)
    for k0 in range(0, K, 64):
        X = np.zeros((min(64, K - k0), N), np.complex64); X[:, i0:i1] = n_fd[None] * BK[k0:k0 + 64].conj()
        Zt[:, k0:k0 + 64] = (sfft.ifft(X, axis=1, workers=int(os.environ.get('FFTW', 8)), overwrite_x=True) * N).T
    return Zt


VW = {'old': 'old', 'new': 'new', 'newh8': 'new', 'newh32': 'new'}
if MODE == 'noise':
    for iseg in range(S0, S0 + CNT):
        path = f'{OUT}/noise{iseg}.npz'
        if os.path.exists(path):
            continue
        rng = np.random.default_rng(5000 + iseg)                     # = n5 / n10 / n17 noise
        n_fd = (rng.standard_normal(L) + 1j * rng.standard_normal(L)).astype(np.complex64)
        Zt = ifft_rows(n_fd); g = g_b8(Zt)
        ref = np.load(f'{D5}/noise_aug{iseg}.npz')['g_b8'].astype(np.float32)     # sanity: same gate values as n14
        assert np.allclose(g[:4096], ref[:4096], rtol=3e-3, atol=0.05), 'gate mismatch'
        idx = np.nonzero(g >= TH_B8)[0]; Zp = np.ascontiguousarray(Zt[idx]); del Zt
        j1 = locate(Zp); res = dict(idx=idx.astype(np.int32))
        for s in SCH:
            v = local_stat(Zp, j1[s], VW[s]); res[f'v_{s}'] = v; res[f'j_{s}'] = j1[s].astype(np.int32)
            # bin maxima and chi^2 on the NTOP largest bins
            a = np.full(N, -np.inf, np.float32); a[idx] = v; a = a.reshape(-1, BIN)
            V = a.max(1); A = a.argmax(1) + np.arange(a.shape[0]) * BIN; res[f'V_{s}'] = V
            top = np.argsort(V)[::-1][:NTOP]; top = top[np.isfinite(V[top])]; o = []
            pos = {int(t): k for k, t in enumerate(idx)}
            for b in top:
                t = int(A[b]); zb, rh, cr = lib_rw(vshift(n_fd, t), int(j1[s][pos[t]]), VW[s]); o.append((b, zb, rh, cr))
            res[f'chi_{s}'] = np.array(o).reshape(-1, 4)
        if iseg == S0:                                                # control vs the n5 harness 'local' (m = 32)
            m5 = {}
            for src in ('noise_seg', 'noise_aug'):
                q = np.load(f'{D5}/{src}{iseg}.npz'); m5.update(zip(q['idx'].tolist(), q['local'][:, 0].tolist()))
            dd = np.array([res['v_old'][k] - m5[t] for k, t in enumerate(idx) if t in m5])
            log('control old vs n5 local32: n', len(dd), 'median |diff|', float(np.median(np.abs(dd))), 'frac |diff| < 0.01', float(np.mean(np.abs(dd) < 0.01)))
        np.savez(path + '.tmp.npz', **res); os.replace(path + '.tmp.npz', path)
        log('segment', iseg, 'passing', len(idx), {s: round(float(res[f'V_{s}'].max()), 2) for s in SCH},
            'h8 = full', round(float(np.mean(j1['newh8'] == j1['new'])), 3), 'h32 = full', round(float(np.mean(j1['newh32'] == j1['new'])), 3))
elif MODE == 'inj':
    H, sh, _, _ = nfw.cached_signals('test', 2000, 22, KIND); H2 = nfw.cached_signals('test', 2000, 23, KIND)[0]
    H = np.concatenate([H, H2]); rng = np.random.default_rng(7); n = len(H)
    u = rng.uniform(size=n); rho = 1 / (1 / 4.0 - u * (1 / 4.0 - 1 / 40.0)); tau0 = rng.uniform(0, nfw.DT, n)
    E = np.exp(2j * np.pi * np.outer(np.arange(-Mw, Mw + 1) * nfw.DT, nfw.F)).astype(np.complex64)
    path = f'{OUT}/inj{S0}.npz'; acc = {k: [] for k in ['idx', 'gb8'] + [f'{p}_{s}' for s in SCH for p in ('v', 'chi')]}
    for i in range(S0, min(S0 + CNT, n)):
        r = np.random.default_rng(10 ** 6 + i); n_fd = (r.standard_normal(L) + 1j * r.standard_normal(L)).astype(np.complex64)
        d = rho[i] * H[i] * np.exp(-2j * np.pi * nfw.F * tau0[i]).astype(np.complex64) + n_fd   # = n5 injection data
        Zt = np.ascontiguousarray((E * d[None]) @ BKC.T); g = g_b8(Zt); j1 = locate(Zt)
        acc['idx'].append(i); acc['gb8'].append(g)
        for s in SCH:
            v = local_stat(Zt, j1[s], VW[s]); vv = np.where(g >= TH_B8, v, -np.inf); acc[f'v_{s}'].append(v)
            if np.isfinite(vv.max()):
                t = int(vv.argmax()); acc[f'chi_{s}'].append(lib_rw(E[t] * d, int(j1[s][t]), VW[s]))
            else:
                acc[f'chi_{s}'].append((0., 0., 1.))
        if (i - S0) % 100 == 0:
            log('inj', i)
    np.savez(path, **{k: np.array(v) for k, v in acc.items()}); log('inj done', S0)
elif MODE == 'analyze':
    FARS = [1e-2, 3e-3, 1e-3]
    segs = sorted(glob.glob(f'{OUT}/noise[0-9]*.npz'), key=lambda f: int(f.split('noise')[-1][:-4])); nseg = len(segs)
    NBv, DIv = {}, {}
    for s in SCH:
        V = np.stack([np.load(f)[f'V_{s}'] for f in segs]); Vc = V.copy()
        for i, f in enumerate(segs):
            c = np.load(f)[f'chi_{s}']
            if len(c):
                bb = c[:, 0].astype(int); Vc[i, bb] = V[i, bb] - np.maximum(0, c[:, 1] - c[:, 2])
        NBv[s], NBv[s + '+chi2'] = V, Vc
    # bank (+chi2) from n17, restricted to the same segments
    TR = np.load(f'{C17}/trig.npz'); Vb = TR['bank_V'][:nseg].copy(); Vbc = Vb.copy()
    for i in range(nseg):
        r = np.load(f'{C17}/bank_noise{i}.npz')['bank']
        if len(r):
            bb = r[:, 0].astype(int); Vbc[i, bb] = r[:, 2]
    NBv['bank'], NBv['bank+chi2'] = Vb, Vbc
    injf = sorted(glob.glob(f'{OUT}/inj[0-9]*.npz')); I = {k: np.concatenate([np.load(f)[k] for f in injf]) for k in np.load(injf[0]).files}
    o = np.argsort(I['idx']); I = {k: v[o] for k, v in I.items()}; ni = len(I['idx'])
    gate = I['gb8'] >= TH_B8
    for s in SCH:
        v = np.where(gate, I[f'v_{s}'], -np.inf).max(1); c = I[f'chi_{s}']
        DIv[s] = v; DIv[s + '+chi2'] = np.where(np.isfinite(v), v - np.maximum(0, c[:, 0] - c[:, 1]), v)
    a22f = [np.load(f) for f in glob.glob(f'{DA}/inj_*.npz')]
    a22 = {k: np.concatenate([q[k] for q in a22f]) for k in a22f[0].files}; o = np.argsort(a22['idx']); a22 = {k: v[o] for k, v in a22.items()}
    rb = np.concatenate([np.load(f)['bank'] for f in glob.glob(f'{C17}/bank_inj*.npz')]); rb = rb[np.argsort(rb[:, 0])]
    II = I['idx']; assert np.array_equal(a22['idx'][II], II) and np.array_equal(rb[II, 0].astype(int), II)
    DIv['bank'] = a22['mx'].max(1)[II]; DIv['bank+chi2'] = rb[II, 2]
    n5f = [np.load(f) for f in glob.glob(f'{D5}/inj_[0-9]*.npz')]
    sig = np.concatenate([q['sigma'] for q in n5f]); wimp = np.concatenate([q['wimp'] for q in n5f]); ix5 = np.concatenate([q['idx'] for q in n5f])
    o = np.argsort(ix5); assert np.array_equal(ix5[o][II], II); w0 = (sig[o] ** 3 * wimp[o])[II]
    rows = np.concatenate([np.load(f'{nfw.NPROJ}/cache/sig_{nfw.tag()}_P_test_n2000_s{s}.npz')['rows'] for s in (22, 23)])
    chip = np.hypot(rows[:, 2], rows[:, 3])[I['idx']]
    ffs = np.load(f'{nfw.NPROJ}/results/n12_ff22_{nfw.tag()}.npz'); ff22 = ffs['ff22'][np.searchsorted(ffs['idx'], I['idx'])]   # as n17
    SPL = {'all': np.ones(ni, bool), 'chi1p>0.67': chip > 0.67, 'FF22<0.8': ff22 < 0.8}
    def vt(nb, det, w):
        s = np.sort(nb.ravel())[::-1]; return np.array([np.sum(w * (det > s[int(f * nb.shape[0] * Tseg)])) for f in FARS])
    PAIRS = [(f'{s}+chi2', 'bank+chi2') for s in SCH] + [(s, 'bank') for s in SCH] + [('new+chi2', 'old+chi2'), ('newh8+chi2', 'new+chi2'), ('newh32+chi2', 'new+chi2')]
    rng = np.random.default_rng(0); res = dict(tag=nfw.tag(), noise_s=nseg * Tseg, ninj=ni, FARS=FARS, splits={})
    print(f'{nseg} segments ({nseg * Tseg:.0f} s), {ni} injections')
    for lab, m in SPL.items():
        wm = w0 * m; res['splits'][lab] = {}
        print(f'-- {lab}: {m.sum()} injections, {wm.sum() / w0.sum():.3f} of the weight; VT ratio at FAR {FARS}')
        for a_, b_ in PAIRS:
            pt = vt(NBv[a_], DIv[a_], wm) / vt(NBv[b_], DIv[b_], wm); bs = []
            for _ in range(200):
                si = rng.integers(0, nseg, nseg); ii = rng.integers(0, ni, ni); w = np.bincount(ii, minlength=ni) * wm
                bs.append(vt(NBv[a_][si], DIv[a_], w) / vt(NBv[b_][si], DIv[b_], w))
            bs = np.array(bs); res['splits'][lab][f'{a_} / {b_}'] = dict(point=pt.tolist(), std=bs.std(0).tolist())
            print(f'   {a_ + " / " + b_:28s} ' + ' '.join(f'{x:.3f}' for x in pt) + '   +- ' + ' '.join(f'{x:.3f}' for x in bs.std(0)))
    json.dump(res, open(f'{OUT}/vt.json', 'w'), indent=1)
