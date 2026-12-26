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


# ======================================================================= modes
if MODE == 'check':
    GQ = noise_q()
    # (1) floor: median single-detector local of samples outside the pre-gate (noise segment 0)
    s0 = np.load(f'{R_}/noise_seg0.npz'); rng = np.random.default_rng(0)
    rg = np.random.default_rng(5000); n_fd0 = (rg.standard_normal(H3.L) + 1j * rg.standard_normal(H3.L)).astype(np.complex64)
    out_pre = np.nonzero(~s0['pre'])[0]; ts = rng.choice(out_pre, 2000, replace=False)
    st = H3.stats_from_Z(zt(n_fd0, ts * DT))
    GQ['floor'] = float(np.median(st['local'][:, MI])); json.dump(GQ, open(f'{OUT}/gateq.json', 'w'))
    log('floor (median local outside pre-gate)', GQ['floor'], 'p5/p95', np.percentile(st['local'][:, MI], [5, 95]))
    # (2) recomputed local / s22 at stored pre-gated samples agree with the stored arrays
    tp = rng.choice(np.nonzero(s0['pre'])[0], 200, replace=False)
    st = H3.stats_from_Z(zt(n_fd0, tp * DT))
    log('local recompute vs stored: max |diff|', float(np.abs(st['local'][:, MI] - s0['local'][tp, MI]).max()))
    b0 = np.load(f'{BR}/noise_bank/seg0.npz')
    r2 = rho2(n_fd0, tp * DT)
    log('s22 recompute vs stored: max |diff|', float(np.abs(r2.max(1) - b0['s22'][tp]).max()), 's22p', float(np.abs((r2 + LP).max(1) - b0['s22p'][tp]).max()))
    # (3) noiseless injections, true draw appended: |x|^2 of the true (j*, e*) vs rho_net^2; flipped dt / swapped detectors
    Hs, sh, rh, eh = pfw.cached_signals(IB, 'test', 4000, 22, True)
    for i in range(5):
        r = np.random.default_rng(3 * 10 ** 6 + i)
        FH, FL, dt = sky(r.uniform(0, 2 * np.pi, 1), np.arcsin(r.uniform(-1, 1, 1)), r.uniform(0, np.pi, 1))
        hp, hc = pfw.polarizations(rh[i], eh[i, 0], eh[i, 1])
        hH = FH[0, 0] * hp + FH[0, 1] * hc; hL = (FL[0, 0] * hp + FL[0, 1] * hc) * np.exp(-2j * np.pi * f * dt[0])
        sn = np.sqrt(np.sum(np.abs(hH) ** 2) + np.sum(np.abs(hL) ** 2)); rho = 20.
        dH, dL = rho * hH / sn, rho * hL / sn
        zH = zt(dH, np.arange(-3, 4) * DT); x1 = np.abs(zH @ H3.U1H) ** 2; a, jh = np.unravel_index(x1.argmax(), x1.shape)
        js = NB[jh, :64]
        res = {}
        for name, ex in [('true', (eh[i, :1], eh[i, 1:2], FH, FL, dt)), ('dt flipped', (eh[i, :1], eh[i, 1:2], FH, FL, -dt)),
                         ('H<->L swapped', (eh[i, :1], eh[i, 1:2], FL, FH, dt))]:
            CS = coh_setup(64, seed=5, extra=ex)
            st, raw = coherent(CS, dH, dL, 0.0, js, ret_raw=True)
            e = len(CS['q']) - 1
            ov = np.einsum('tjr,jr->tj', raw['yH'], raw['WH'][:, :, e]) + np.array([[np.sum(raw['yL'][(o + MLW) * 16 + CS['q'][e], j] * raw['WL'][j, :, e])
                                                                                 for j in range(len(js))] for o in range(-HC, HC + 1)])
            x2 = (np.abs(ov) * raw['isq'][:, e][None]) ** 2
            res[name] = round(float(x2.max() / rho ** 2), 4)
        log(f'inj {i}: dt {dt[0]*1e3:.2f} ms  |x|^2 / rho_net^2 for the true orientation/sky:', res)
    # (4) noise only: fixed (j, e) overlap is chi2_2 (mean 2)
    rgL = np.random.default_rng(5048); n_fdL = (rgL.standard_normal(H3.L) + 1j * rgL.standard_normal(H3.L)).astype(np.complex64)
    CS = coh_setup(64, seed=5); vals = []
    for tc in np.random.default_rng(1).uniform(1, 120, 40):
        _, raw = coherent(CS, n_fd0, n_fdL, tc, np.arange(3), ret_raw=True)
        e = 7; ov = raw['yH'][HC, 1] @ raw['WH'][1, :, e] + raw['yL'][MLW * 16 + CS['q'][e], 1] @ raw['WL'][1, :, e]
        vals.append(float((abs(ov) * raw['isq'][1, e]) ** 2))
    log('noise fixed (j,e) |x|^2: mean', np.mean(vals), '(expect 2), n', len(vals))
    sys.exit(0)

if MODE in ('conv', 'inj'):
    GQ = noise_q(); assert 'floor' in GQ, 'run check first'
    Hs, sh, rh, eh = pfw.cached_signals(IB, 'test', 4000, 22, True); del Hs
    rng = np.random.default_rng(7); n = len(rh)
    u = rng.uniform(size=n); RHO = 1 / (1 / 4.0 - u * (1 / 4.0 - 1 / 40.0)); WIMP = RHO ** -2
    TAU0 = rng.uniform(0, fw.DT, n)
    NES = [1024, 4096, 16384] if MODE == 'conv' else [NE]
    CSS = {ne: coh_setup(ne) for ne in NES}
    tH = np.arange(-MW, MW + 1) * DT; tL = np.arange(-MW - WIN, MW + WIN + 1) * DT
    START, COUNT = (int(ARGV[2]), int(ARGV[3])) if MODE == 'inj' else (0, 40)
    sel = list(range(START, min(START + COUNT, n)))
    path = f'{OUT}/inj_{START}.npz' if MODE == 'inj' else f'{OUT}/conv.npz'
    if os.path.exists(path):
        sys.exit(0)
    acc = {k: [] for k in ['idx', 'rho', 'wimp', 'signet', 'sigH', 'sigL', 'dt', 'inc', 'b22n', 'locH', 'locL', 'b22pH'] + [f'coh{ne}' for ne in NES]}
    part = path.replace('.npz', '.part.npz')
    if os.path.exists(part):   # resume
        z = np.load(part); acc = {kk: list(z[kk]) for kk in acc}
    for k, i in enumerate(sel):
        if i in acc['idx']:
            continue
        r = np.random.default_rng(3 * 10 ** 6 + i)
        FH, FL, dt = sky(r.uniform(0, 2 * np.pi, 1), np.arcsin(r.uniform(-1, 1, 1)), r.uniform(0, np.pi, 1))
        hp, hc = pfw.polarizations(rh[i], eh[i, 0], eh[i, 1])
        hH = FH[0, 0] * hp + FH[0, 1] * hc; hL = (FL[0, 0] * hp + FL[0, 1] * hc) * np.exp(-2j * np.pi * f * dt[0])
        sH, sL = np.sqrt(np.sum(np.abs(hH) ** 2)), np.sqrt(np.sum(np.abs(hL) ** 2)); sn = np.hypot(sH, sL)
        ph = np.exp(-2j * np.pi * f * TAU0[i])
        rH = np.random.default_rng(10 ** 6 + i); nH = rH.standard_normal(H3.L) + 1j * rH.standard_normal(H3.L)
        rL = np.random.default_rng(2 * 10 ** 6 + i); nL = rL.standard_normal(H3.L) + 1j * rL.standard_normal(H3.L)
        dH = (RHO[i] * hH / sn * ph + nH).astype(np.complex64); dL = (RHO[i] * hL / sn * ph + nL).astype(np.complex64)
        locH, j1H, _ = single(dH, tH, GQ); locL, j1L, _ = single(dL, tL, GQ)
        mL = maximum_filter1d(locL, size=2 * WIN + 1)[WIN:WIN + len(tH)]
        inc = locH + mL; a = int(inc.argmax())
        dl = a + int(np.argmax(locL[a:a + 2 * WIN + 1]))           # L index (tL grid) of the best lag
        js = union_nb(j1H[a], j1L[dl])
        for ne in NES:
            acc[f'coh{ne}'].append(float(coherent(CSS[ne], dH, dL, tH[a], js).max()))
        r2H, r2L = rho2(dH, tH), rho2(dL, tL)
        acc['b22n'].append(float(b22net(r2H, r2L, len(tH)).max())); acc['b22pH'].append(float((r2H + LP).max()))
        acc['inc'].append(float(inc.max())); acc['locH'].append(float(locH.max())); acc['locL'].append(float(locL.max()))
        for kk, v in [('idx', i), ('rho', RHO[i]), ('wimp', WIMP[i]), ('signet', sn), ('sigH', sH), ('sigL', sL), ('dt', dt[0])]:
            acc[kk].append(v)
        if k % 10 == 9:
            np.savez(part, **{kk: np.array(v) for kk, v in acc.items()})
        if k % 25 == 0:
            log('inj', i, 'rho', round(RHO[i], 1), {kk: round(acc[kk][-1], 1) for kk in ['inc', 'b22n'] + [f'coh{ne}' for ne in NES]})
    if MODE == 'conv':   # noise side: coherent statistic at the top 60 'inc' background bins for each NE
        B = np.load(f'{OUT}/bins.npz'); V = B['incV']; S_ = {}
        def seg(i):
            if i not in S_:
                s_ = np.load(f'{R_}/noise_seg{i}.npz'); rg = np.random.default_rng(5000 + i)
                S_[i] = (np.where(np.isfinite(s_['local'][:, MI]), s_['local'][:, MI], GQ['floor']).astype(np.float32), s_['j1'].astype(np.int64),
                         (rg.standard_normal(H3.L) + 1j * rg.standard_normal(H3.L)).astype(np.complex64))
            return S_[i]
        nz = {ne: [] for ne in NES}
        for o in np.argsort(-V.ravel())[:60]:
            k, i, b = np.unravel_index(o, V.shape); l = 48 + (i + k) % 48
            a = b * BIN + int(B['incA'][k, i, b]); LH, JH, NH = seg(i); LL, JL, NL = seg(l)
            lo, hi = max(a - WIN, 0), min(a + WIN + 1, len(LH)); dl = lo + int(np.argmax(LL[lo:hi]))
            js = union_nb(JH[a], JL[dl])
            for ne in NES:
                nz[ne].append(float(coherent(CSS[ne], NH, NL, a * DT, js).max()))
        for ne in NES:
            acc[f'noise_coh{ne}'] = nz[ne]
        acc['noise_inc'] = list(np.sort(V.ravel())[::-1][:60])
        log('noise coh (first 10):', {ne: np.round(nz[ne][:10], 1).tolist() for ne in NES})
    np.savez(path, **{kk: np.array(v) for kk, v in acc.items()})
    if os.path.exists(part):
        os.remove(part)
    log('done')
    sys.exit(0)

if MODE == 'bins':   # cheap per-bin maxima of inc and of the b22 upper bound U = s22p_H + max s22_L, all slides
    GQ = noise_q()
    S = [np.load(f'{R_}/noise_seg{i}.npz') for i in range(96)]
    LOC = [np.where(np.isfinite(s['local'][:, MI]), s['local'][:, MI], GQ['floor']).astype(np.float32) for s in S]
    MLOC_ = [maximum_filter1d(l, size=2 * WIN + 1) for l in LOC]
    Bk = [np.load(f'{BR}/noise_bank/seg{i}.npz') for i in range(96)]
    MS22 = [maximum_filter1d(b['s22'], size=2 * WIN + 1) for b in Bk]
    out = {k: np.zeros((NSL, 48, len(LOC[0]) // BIN), np.float32) for k in ('incV', 'UV')}
    outa = {k: np.zeros((NSL, 48, len(LOC[0]) // BIN), np.int32) for k in ('incA', 'UA')}
    for k in range(NSL):
        for i in range(48):
            l = 48 + (i + k) % 48
            x = (LOC[i] + MLOC_[l]).reshape(-1, BIN); out['incV'][k, i] = x.max(1); outa['incA'][k, i] = x.argmax(1)
            u = (Bk[i]['s22p'] + MS22[l]).reshape(-1, BIN); out['UV'][k, i] = u.max(1); outa['UA'][k, i] = u.argmax(1)
    np.savez(f'{OUT}/bins.npz', **out, **outa, Tn=NSL * 48 * len(LOC[0]) * DT)
    log('bins done, T', NSL * 48 * len(LOC[0]) * DT)
    sys.exit(0)

if MODE == 'b22all':   # exact b22n per bin for every slide: per-template SNR^2 series by FFT, template chunks
    import scipy.fft as sfft
    PALL = np.concatenate([pf.prod_filters(*b)[:, 0] for b in PBL])          # NT x L
    NFD = []
    for i in range(96):
        rg = np.random.default_rng(5000 + i); NFD.append((rg.standard_normal(H3.L) + 1j * rg.standard_normal(H3.L)).astype(np.complex64))
    N_ = H3.N; i0_, i1_ = H3.i0, H3.i0 + H3.L
    best = np.full((NSL, 48, N_), -np.inf, np.float32); s22chk = np.zeros((96, N_), np.float32)

    @numba.njit(parallel=True, cache=True)
    def comb(Hs, MLs, lp, best, nsl):
        nH, c, n = Hs.shape
        for p in numba.prange(nsl * nH):
            k = p // nH; i = p % nH; l = (i + k) % nH
            for j in range(c):
                for t in range(n):
                    v = Hs[i, j, t] + lp[j] + MLs[l, j, t]
                    if v > best[k, i, t]:
                        best[k, i, t] = v

    CH = 48
    for c0 in range(0, NT, CH):
        P = PALL[c0:c0 + CH]; c = len(P)
        ser = np.empty((96, c, N_), np.float32)
        for i in range(96):
            X = np.zeros((c, N_), np.complex64); X[:, i0_:i1_] = NFD[i][None] * P.conj()
            ser[i] = np.abs(sfft.ifft(X, axis=1, workers=24, overwrite_x=True) * N_) ** 2
        np.maximum(s22chk, ser.max(1), out=s22chk)
        MLs = maximum_filter1d(ser[48:], size=2 * WIN + 1, axis=2, mode='wrap')
        comb(ser[:48], MLs, LP[c0:c0 + c], best, NSL)
        log('templates', c0 + c, 'of', NT)
    for i in (0, 50, 95):
        log('seg', i, 's22 vs stored max |diff|', float(np.abs(s22chk[i] - np.load(f'{BR}/noise_bank/seg{i}.npz')['s22']).max()))
    bb = best.reshape(NSL, 48, -1, BIN)
    np.savez(f'{OUT}/b22all.npz', V=bb.max(3), A=bb.argmax(3).astype(np.int32))
    log('done')
    sys.exit(0)

if MODE == 'cand':   # exact coherent / b22n on candidate bins.  cand coh NCAND  |  cand b22 NMIN
    GQ = noise_q(); B = np.load(f'{OUT}/bins.npz'); Tn = float(B['Tn']); kind = ARGV[2]
    S = [np.load(f'{R_}/noise_seg{i}.npz') for i in range(96)]
    LOC = [np.where(np.isfinite(s['local'][:, MI]), s['local'][:, MI], GQ['floor']).astype(np.float32) for s in S]
    J1 = [s['j1'].astype(np.int64) for s in S]
    NFD = []
    for i in range(96):
        rg = np.random.default_rng(5000 + i); NFD.append((rg.standard_normal(H3.L) + 1j * rg.standard_normal(H3.L)).astype(np.complex64))
    NSEG = len(LOC[0])
    if kind == 'coh':
        NCAND = int(ARGV[3]); CS = coh_setup(NE)
        V = B['incV']; order = np.argsort(-V.ravel())[:NCAND]
        PART, NPART = (int(x) for x in os.environ.get('CPART', '0/1').split('/'))
        CSKIP = int(os.environ.get('CSKIP', 0))       # skip the top CSKIP bins (evaluated by an earlier set of parts)
        order = order[CSKIP:][PART::NPART]
        path = f'{OUT}/cand_coh_NE{NE}' + (f'_s{CSKIP}' if CSKIP else '') + (f'_p{PART}of{NPART}' if NPART > 1 else '') + '.npz'
        done = dict(np.load(path)) if os.path.exists(path) else {'flat': np.zeros(0, np.int64), 'val': np.zeros(0, np.float32)}
        sdone = set(done['flat'].tolist()); todo = [o for o in order if o not in sdone]
        flat, val = list(done['flat']), list(done['val'])
        for c, o in enumerate(todo):
            k, i, b = np.unravel_index(o, V.shape); l = 48 + (i + k) % 48
            a = b * BIN + int(B['incA'][k, i, b])
            lo, hi = max(a - WIN, 0), min(a + WIN + 1, NSEG)
            dl = lo + int(np.argmax(LOC[l][lo:hi]))
            js = union_nb(J1[i][a], J1[l][dl])
            flat.append(o); val.append(float(coherent(CS, NFD[i], NFD[l], a * DT, js).max()))
            if c % 200 == 0 or c == len(todo) - 1:
                np.savez(path, flat=np.array(flat), val=np.array(val, np.float32)); log('coh cand', c, 'of', len(todo), 'inc', float(V.ravel()[o]), 'coh', val[-1])
    else:   # exact b22n: descending U until the NMIN-th largest exact value >= next U
        NMIN = int(ARGV[3]); V = B['UV']; order = np.argsort(-V.ravel()); Uf = V.ravel()
        path = f'{OUT}/cand_b22.npz'
        flat, val = [], []
        tB = np.arange(BIN) * DT; tBL = np.arange(-WIN, BIN + WIN) * DT
        for c, o in enumerate(order):
            k, i, b = np.unravel_index(o, V.shape); l = 48 + (i + k) % 48
            t0 = b * BIN * DT
            v = float(b22net(rho2(NFD[i], t0 + tB), rho2(NFD[l], t0 + tBL), BIN).max())
            if v > Uf[o] + 1e-2:
                log('WARNING exact > U (segment edge?)', k, i, b, v, float(Uf[o]))
            flat.append(o); val.append(v)
            if len(val) >= NMIN and np.sort(val)[::-1][NMIN - 1] >= Uf[order[c + 1]]:
                break
            if c % 100 == 0:
                log('b22 cand', c, 'U', float(Uf[o]), 'exact', v)
        np.savez(path, flat=np.array(flat), val=np.array(val, np.float32)); log('b22 exact bins', len(val))
    sys.exit(0)

if MODE == 'analyze':
    B = np.load(f'{OUT}/bins.npz'); Tn = float(B['Tn'])
    I = [np.load(p) for p in sorted(glob.glob(f'{OUT}/inj_*.npz'))]
    inj = {k: np.concatenate([q[k] for q in I]) for k in I[0].files}
    NEk = f'coh{NE}'
    w = inj['signet'] ** 3 * inj['wimp']
    shape = B['incV'].shape
    def full(fn):
        a = np.full(np.prod(shape), -np.inf, np.float32)
        for g in sorted(glob.glob(fn.replace('.npz', '*.npz'))):
            z = np.load(g); a[z['flat']] = z['val']
        return a.reshape(shape)
    NZ = {'inc': B['incV'], 'coh': full(f'{OUT}/cand_coh_NE{NE}.npz'), 'b22n': np.load(f'{OUT}/b22all.npz')['V']}
    IV = {'inc': inj['inc'], 'coh': inj[NEk], 'b22n': inj['b22n']}
    ncoh = int(np.isfinite(NZ['coh']).sum())
    def thr(v, far):
        return float(np.sort(v.ravel())[::-1][int(far * Tn)])
    def vt(k, si, ii, far):
        th = thr(NZ[k][:, si], far); return np.sum(w[ii] * (IV[k][ii] >= th)) / np.sum(w[ii])
    rng = np.random.default_rng(0); res = {'Tn': Tn, 'n_inj': len(w), 'NE': NE, 'n_coh_cand': ncoh, 'far': {}}
    for far in FARS:
        th = {k: thr(v, far) for k, v in NZ.items()}
        # coherent threshold must sit well above the lowest evaluated candidate (else more candidates are needed)
        cv = NZ['coh'][np.isfinite(NZ['coh'])]
        pt = {k: vt(k, np.arange(48), np.arange(len(w)), far) for k in NZ}
        bs = {k: [] for k in ('coh/b22n', 'inc/b22n', 'coh/inc')}
        for _ in range(300):
            si = rng.integers(0, 48, 48); ii = rng.integers(0, len(w), len(w))
            v = {k: vt(k, si, ii, far) for k in NZ}
            for p in bs:
                a_, b_ = p.split('/'); bs[p].append(v[a_] / v[b_])
        res['far'][str(far)] = {'thr': th, 'vt': pt, 'n_above_coh': int((cv >= th['coh']).sum()),
                                'coh_cand_min': float(cv.min()),
                                'ratio': {p: {'point': pt[p.split('/')[0]] / pt[p.split('/')[1]], 'std': float(np.std(v))} for p, v in bs.items()}}
        print(far, json.dumps(res['far'][str(far)]))
    json.dump(res, open(f'{OUT}/analysis_NE{NE}.json', 'w'), indent=1)
