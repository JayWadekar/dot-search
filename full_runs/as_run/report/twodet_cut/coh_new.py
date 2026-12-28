import sys; sys.path.insert(0, "@RUNS@/precessing/scripts")
"""T1: idealized two-detector (H1 + L1) proof of principle for the BBH_2 precessing (P_pop) library.
Same O4a ASD and independent Gaussian noise in both detectors; real H1/L1 geometry (antenna patterns, delays).
Statistics (all on the same data):
  coh  : coherent MargSVD. Draws e = (iota, phi_ref, ra, dec, psi) shared by the detectors; per draw the stacked
         overlap x = sum_d <w_d,je Q_j, z_d(t + dt_d)> / sqrt(sum_d |w_d,je|^2), same amplitude/phase table GT as the
         harness, LW = 1.5 log(sum_d |w_d|^2) + log w_j (normalized over all J x NE). Evaluated on the union of the
         two detectors' m = 64 neighbour lists, at H samples a* +- 8 (a* = argmax of 'inc' in the window/bin);
         the L data are evaluated on a 1/16-sample grid (sub-sample delays).
  inc  : incoherent MargSVD, local_H(t) + max_|d|<=W local_L(t+d) (single-detector LOCAL m=64, NE=256 harness
         draws). Samples outside the harness noise pre-gate get the floor value FLOOR (median local of such samples).
  b22n : (2,2)-only bank, same-template coincidence: max_j [rho2_H,j(t) + 2 log pi_j + max_|d|<=W rho2_L,j(t+d)].
Noise: the 96 stored BBH_2 noise segments (rng(5000+iseg)), H = 0..47, L = 48..95, time slides k: H_i with L_{48+(i+k)%48}.
Injections: the P_pop test rows / (iota, phi_ref) of the single-detector run, new sky + psi (rng(3e6+i)), network SNR
rho_net from the harness law (rng(7)), weights sigma_net^3 wimp. Noise: H rng(1e6+i) (as the harness), L rng(2e6+i).
Modes: check | conv | inj START COUNT | bins | cand | analyze       (cwd precessing/scripts)
Output: precessing/results/t1_twodet_BBH2/"""
import os, sys, glob, json, time
import numpy as np
IB = 2
os.environ.update(IB='2', POP='1', PS='n24000_K100_no48', RR='8', KB='100', PBANKS='7_0', SUB='1')
os.environ.pop('PREGATE', None)
MODE = sys.argv[1]; ARGV = list(sys.argv)
PP = '@RUNS@'
OUT = f'{PP}/precessing/results/t1_twodet_BBH2'; os.makedirs(OUT, exist_ok=True)
R_ = f'{PP}/precessing/results/p3_BBH2_P_pop'; BR = f'{PP}/pareto/results/BBH2'
DT, BIN, WIN, MW, HC, SUBS, MLW = 1 / 2048, 256, 22, 40, 8, 16, 31
NE = int(os.environ.get('NE', 4096)); NSL = int(os.environ.get('NSL', 16)); MI = 3
FARS = [1e-3, 3e-4, 1e-4]
T0 = time.time()
def log(*a):
    print(f'[{time.time()-T0:7.0f}s]', *a, flush=True)

if MODE == 'analyze':
    H3 = None
else:
    import numba, lal
    from scipy.special import logsumexp
    from scipy.ndimage import maximum_filter1d
    sys.argv = ['p3_harness.py', 'P', 'maxj', '0', '0']   # maxj COUNT 0: no harness mode runs, nothing written
    import p3_harness as H3
    import pfw, prod_filters as pf
    pfw.init_worker(IB)
    fw = pfw.fw; f = H3.f.astype(np.float64); BK, Q, W, J, R, NB = H3.BK, H3.Q, H3.W, H3.J, H3.R, H3.NB
    BKC = np.ascontiguousarray(BK.conj().T)                       # L x K
    GT, INV = H3.GT, H3.INV
    DH, DL = lal.cached_detector_by_prefix['H1'], lal.cached_detector_by_prefix['L1']
    GPS = 1e9; GMST = lal.GreenwichMeanSiderealTime(GPS) % (2 * np.pi)


def geo(n, rng):
    """Isotropic (iota, phi_ref, ra, dec, psi) -> iota, phi, FH (n,2), FL (n,2), dt = t_L - t_H."""
    iota = np.arccos(rng.uniform(-1, 1, n)); phi = rng.uniform(0, 2 * np.pi, n)
    ra = rng.uniform(0, 2 * np.pi, n); dec = np.arcsin(rng.uniform(-1, 1, n)); psi = rng.uniform(0, np.pi, n)
    return (iota, phi) + sky(ra, dec, psi)


def sky(ra, dec, psi):
    FH = np.array([lal.ComputeDetAMResponse(DH.response, a, d, p, GMST) for a, d, p in zip(ra, dec, psi)])
    FL = np.array([lal.ComputeDetAMResponse(DL.response, a, d, p, GMST) for a, d, p in zip(ra, dec, psi)])
    dt = np.array([lal.TimeDelayFromEarthCenter(DL.location, a, d, GPS) - lal.TimeDelayFromEarthCenter(DH.location, a, d, GPS)
                   for a, d in zip(ra, dec)])
    return FH, FL, dt


def coh_setup(ne, seed=99, extra=None):
    """Coherent draws: conj weights per detector for all J are formed on the fly; here c_d (ne x 42), fine delays q,
    and the global normalization of LW. extra: optional (iota, phi, FH, FL, dt) rows appended (checks)."""
    io, ph, FH, FL, dt = geo(ne, np.random.default_rng(seed))
    if extra is not None:
        io, ph = np.r_[io, extra[0]], np.r_[ph, extra[1]]; FH, FL, dt = np.r_[FH, extra[2]], np.r_[FL, extra[3]], np.r_[dt, extra[4]]
    import pmsl
    cH = pmsl.ext_coeffs(np.c_[io, ph, FH]); cL = pmsl.ext_coeffs(np.c_[io, ph, FL])
    q = np.round(dt / DT * SUBS).astype(np.int64)
    lw_all = np.empty((J, len(io)), np.float32)
    for c0 in range(0, J, 200):
        Wc = W[c0:c0 + 200]
        n2 = (np.abs(np.einsum('ei,jir->jer', cH, Wc)) ** 2).sum(2) + (np.abs(np.einsum('ei,jir->jer', cL, Wc)) ** 2).sum(2)
        lw_all[c0:c0 + 200] = 1.5 * np.log(n2) + np.log(H3.wj[c0:c0 + 200])[:, None]
    lnorm = float(logsumexp(lw_all))
    return dict(cH=cH, cL=cL, q=q, lw=lw_all - lnorm, dt=dt)


if MODE != 'analyze':
    @numba.njit(parallel=True, fastmath=True, cache=True)
    def coh_kernel(yH, yL, WH, WL, q, off, M, isq, LW, gt, inv, out):
        na, nj, r = yH.shape; ne = WH.shape[2]; ng = len(gt)
        for p in numba.prange(na * nj):
            a = p // nj; j = p % nj
            base = (off[a] + M) * 16
            vmax = np.float32(-1e30); s = np.float32(0.)
            for e in range(ne):
                il = base + q[e]
                re = np.float32(0.); im = np.float32(0.)
                for k in range(r):
                    x = yH[a, j, k]; w = WH[j, k, e]
                    re += x.real * w.real - x.imag * w.imag; im += x.real * w.imag + x.imag * w.real
                    x = yL[il, j, k]; w = WL[j, k, e]
                    re += x.real * w.real - x.imag * w.imag; im += x.real * w.imag + x.imag * w.real
                xx = np.sqrt(re * re + im * im) * isq[j, e] * inv
                ix = int(xx)
                if ix > ng - 1:
                    ix = ng - 1
                v = gt[ix] + LW[j, e]
                if v > vmax:
                    s = s * np.exp(vmax - v) + np.float32(1.); vmax = v
                else:
                    s += np.exp(v - vmax)
            out[a, j] = vmax + np.log(s)

    def zt(d, times):
        """z(t) = sum_f d(f) exp(2 pi i f t) conj(B(f)) at the given times (s) -> (n, K) (harness convention)."""
        out = np.empty((len(times), BK.shape[0]), np.complex64)
        for c in range(0, len(times), 512):
            E = np.exp(2j * np.pi * np.outer(times[c:c + 512], f)).astype(np.complex64)
            out[c:c + 512] = (E * d[None].astype(np.complex64)) @ BKC
        return out

    def coherent(CS, dH, dL, tc, js, ret_raw=False):
        """Coherent statistic at H samples tc + (-HC..HC) (tc in s), L on a 1/16-sample grid; js: library points."""
        js = np.asarray(js)
        offs = np.arange(-HC, HC + 1)
        zH = zt(dH, tc + offs * DT)
        zL = zt(dL, tc + np.arange(-MLW * SUBS, MLW * SUBS + 1) / SUBS * DT)
        Qc = Q[js].conj()                                                       # nj x r x K
        yH = np.ascontiguousarray(np.einsum('tK,jrK->tjr', zH, Qc).astype(np.complex64))
        yL = np.ascontiguousarray(np.einsum('tK,jrK->tjr', zL, Qc).astype(np.complex64))
        wH = np.einsum('ei,jir->jre', CS['cH'], W[js]); wL = np.einsum('ei,jir->jre', CS['cL'], W[js])
        isq = (1 / np.sqrt((np.abs(wH) ** 2).sum(1) + (np.abs(wL) ** 2).sum(1))).astype(np.float32)
        WH = np.ascontiguousarray(wH.conj().astype(np.complex64)); WL = np.ascontiguousarray(wL.conj().astype(np.complex64))
        out = np.empty((len(offs), len(js)), np.float32)
        coh_kernel(yH, yL, WH, WL, CS['q'], offs, MLW, isq, np.ascontiguousarray(CS['lw'][js]), GT, INV, out)
        st = 2 * logsumexp(out, axis=1)
        if ret_raw:
            return st, dict(yH=yH, yL=yL, WH=WH, WL=WL, isq=isq)
        return st

    # ---- (2,2) bank
    PDEF = '2_0,2_1,2_2,3_1,3_2'
    PBL = [tuple(int(x) for x in b.split('_')) for b in PDEF.split(',')]
    P22 = np.concatenate([pf.prod_filters(*b)[:, 0] for b in PBL])               # NT x L
    LP = 2 * np.concatenate([np.load(f'{pfw.PPROJ}/cache/prior_BBH_{b[0]}_{b[1]}.npz')['logpi_nf0'] for b in PBL]).astype(np.float32)
    P22C = np.ascontiguousarray(P22.conj().T); NT = len(P22); del P22

    def rho2(d, times):
        out = np.empty((len(times), NT), np.float32)
        for c in range(0, len(times), 128):
            E = np.exp(2j * np.pi * np.outer(times[c:c + 128], f)).astype(np.complex64)
            out[c:c + 128] = np.abs((E * d[None].astype(np.complex64)) @ P22C) ** 2
        return out

    def b22net(rH, rL, nH):
        """rH (nH, NT) at H samples 0..nH-1, rL (nH + 2 WIN, NT) at H samples -WIN..nH-1+WIN -> per-sample network."""
        mL = maximum_filter1d(rL, size=2 * WIN + 1, axis=0)[WIN:WIN + nH]
        return (rH + LP[None] + mL).max(1)

    # ---- noise-gate quantiles (as q14) and floor
    def noise_q():
        p = f'{OUT}/gateq.json'
        if os.path.exists(p):
            return json.load(open(p))
        S = [np.load(f'{R_}/noise_seg{i}.npz') for i in range(96)]
        g = dict(x1q=float(np.quantile(np.concatenate([s['x1'] for s in S]), 1 - 0.015)),
                 subq=float(np.quantile(np.concatenate([s['sub'] for s in S]), 1 - 0.015)))
        json.dump(g, open(p, 'w')); return g

    def single(d, times, GQ):
        """Single-detector harness stats at the given times -> local m=64 (floored outside the pre-gate), j1, x1."""
        st = H3.stats_from_Z(zt(d, times))
        pre = (st['gate'][:, 0] > H3.E5_PRE) | (st['x1'] >= GQ['x1q']) | (st['sub'] >= GQ['subq'])
        loc = np.where(pre, st['local'][:, MI], GQ['floor']).astype(np.float32)
        return loc, st['j1'].astype(np.int64), st['local'][:, MI]

    def union_nb(jh, jl):
        return np.union1d(NB[jh, :64], NB[jl, :64])


# ---- coherent statistic of the candidates of the subspace cut at p = 0.03 that the stored run did not evaluate at the same time: coh PART NPART
part, npart = int(ARGV[2]), int(ARGV[3]); H_ = f'{PP}/report/twodet_cut/'; F = json.load(open(f'{OUT}/gateq.json'))['floor']; nT = 262144
S = [np.load(H_ + f'n_{i}.npz') for i in range(96)]; t = np.sort(np.concatenate([s['cut'] for s in S]))[::-1][int(0.03 * nT * 96)]; L = []
for s in S:
    a = np.full(nT, F, np.float32); m = s['cut'] >= t; a[s['k'][m]] = s['loc'][m]; L.append(a)
M = [maximum_filter1d(x, 2 * WIN + 1) for x in L[48:]]; B = np.load(f'{OUT}/bins.npz'); done = np.zeros(B['incV'].size, bool)
for p in glob.glob(f'{OUT}/cand_coh_NE4096*.npz'): done[np.load(p)['flat']] = True
done = done.reshape(B['incV'].shape); todo = []; same = 0
for k in range(16):
    for i in range(48):
        x = (L[i] + M[(i + k) % 48]).reshape(-1, BIN); v, a = x.max(1), x.argmax(1)
        for b in np.nonzero(v >= 8)[0]:
            if done[k, i, b] and abs(int(a[b]) - int(B['incA'][k, i, b])) <= 4: same += 1
            else: todo.append((k, i, b, b * BIN + int(a[b])))
if part == 0: log('unchanged', same, 'to evaluate', len(todo))
CS = coh_setup(4096); J1 = {}; NF = {}; fl, va = [], []
def seg(i):
    if i not in NF:
        r = np.random.default_rng(5000 + i); NF[i] = (r.standard_normal(H3.L) + 1j * r.standard_normal(H3.L)).astype(np.complex64); J1[i] = np.load(f'{R_}/noise_seg{i}.npz')['j1'].astype(np.int64)
    return NF[i], J1[i]
if part == 0:       # reproduce stored values
    z = np.load(sorted(glob.glob(f'{OUT}/cand_coh_NE4096_p0of4.npz'))[0]); S0 = {}
    for o, v in list(zip(z['flat'], z['val']))[:3]:
        k, i, b = np.unravel_index(o, B['incV'].shape); l = 48 + (i + k) % 48; a = b * BIN + int(B['incA'][k, i, b]); s = np.load(f'{R_}/noise_seg{l}.npz')['local'][:, MI]; s = np.where(np.isfinite(s), s, F); lo = max(a - WIN, 0); dl = lo + int(np.argmax(s[lo:a + WIN + 1]))
        log('check', float(coherent(CS, seg(i)[0], seg(l)[0], a * DT, union_nb(seg(i)[1][a], seg(l)[1][dl])).max()), 'stored', float(v))
for n_, (k, i, b, a) in enumerate(todo[part::npart]):
    l = 48 + (i + k) % 48; lo = max(a - WIN, 0); dl = lo + int(np.argmax(L[l][lo:a + WIN + 1]))
    fl.append((k, i, b)); va.append(float(coherent(CS, seg(i)[0], seg(l)[0], a * DT, union_nb(seg(i)[1][a], seg(l)[1][dl])).max()))
    if n_ == 20: log(n_)
np.savez(H_ + f'c_{part}.npz', pos=np.array(fl), val=np.array(va)); log('done', len(va), 'max', max(va))
