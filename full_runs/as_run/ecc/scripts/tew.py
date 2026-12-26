"""TEOBResumS-Dali (eccentric + precessing + higher modes) on the project grid, as esw.py (SEOBNRv5EHM) does for aligned spins.
Model: github.com/teobresums/teobresums branch Dali, commit ae3ca67 (2026-12-04), built into ecc/.venv (module EOBRun_module).
row = [m1, m2, s1x, s1y, s1z, s2x, s2y, s2z, e, ell]: spins (dimensionless) and e at the start frequency F22 (orbit-averaged (2,2)
frequency, TEOB 'initial_frequency', ecc_freq ORBAVGD); ell = MEAN anomaly (converted to TEOB's true anomaly by Kepler's equation).
All co-precessing modes l <= 4 (k = 0..8) are requested; the inertial-frame modes (all m, l <= 4) are returned by TEOB's twist.
Same whitening, canonical alignment (|h22| peak at t = 0, rotation about z so that arg h22(peak) = 0, linear-free slope from
(m1, m2, s1z, s2z)) and 42-dim decomposition [A_lm ; B_lm] as esw / pmsl."""
from __future__ import annotations
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import esw  # noqa: E402
fw, pfw, pmsl = esw.fw, esw.pfw, esw.pmsl
F22 = float(os.environ.get('F22', 10.0)); COMMIT = 'ae3ca67'
KLM = {0: (2, 1), 1: (2, 2), 2: (3, 1), 3: (3, 2), 4: (3, 3), 5: (4, 1), 6: (4, 2), 7: (4, 3), 8: (4, 4)}
_G = esw._G
GCUT = float(os.environ.get('GCUT', 0.1)); GS = f'_g{GCUT:g}' if GCUT else ''   # glitch cut, in cache names
LL = np.array([l for (l, m) in esw.LM] * 2)
init_worker = esw.init_worker


def true_anomaly(ell, e):
    E = np.asarray(ell, float).copy()
    for _ in range(50):
        E = E - (E - e * np.sin(E) - ell) / (1 - e * np.cos(E))
    return 2 * np.arctan2(np.sqrt(1 + e) * np.sin(E / 2), np.sqrt(1 - e) * np.cos(E / 2))


def teob_pars(row, iota=0., phi=0., hpc=False, srate=None):
    m1, m2 = float(row[0]), float(row[1]); s1, s2 = row[2:5], row[5:8]; e = float(row[8])
    return dict(M=m1 + m2, q=m1 / m2, chi1x=float(s1[0]), chi1y=float(s1[1]), chi1z=float(s1[2]), chi2x=float(s2[0]), chi2y=float(s2[1]),
                chi2z=float(s2[2]), chi1=float(s1[2]), chi2=float(s2[2]), LambdaAl2=0., LambdaBl2=0., ecc=e,
                anomaly=float(true_anomaly(float(row[9]) % (2 * np.pi), e)) % (2 * np.pi), distance=1., inclination=float(iota),
                coalescence_angle=float(phi), domain=0, use_geometric_units='no', initial_frequency=F22, interp_uniform_grid='yes',
                srate_interp=float(srate or 1 / fw.DT), use_mode_lm=list(KLM), arg_out='yes', output_hpc='yes' if hpc else 'no',
                spin_flx='EOB')


def td_modes(row, modes=None, sign=-1):
    """-> (t, {(l, m): complex TD mode}) at 1 Mpc on dt = fw.DT. TEOB returns [amplitude, phase] per key: 'k' (m > 0), '-k' (m < 0),
    'l0' (m = 0); h_lm = A exp(sign i phi), sign checked against TEOB's own polarizations in t1_teob_checks.py."""
    import EOBRun_module as E
    t, _, _, hlm, _ = E.EOBRunPy(teob_pars(row))
    M = float(row[0]) + float(row[1]); nu = float(row[0]) * float(row[1]) / M ** 2
    amp = M * nu * 1476.6250385 / 3.0856775814913673e22     # arg_out hlm are h_lm D / (nu M): strain at 1 Mpc (t1b_amp.py)
    h = {}
    for key, (A, ph) in hlm.items():
        if key.startswith('-'):
            l, m = KLM[int(key[1:])]; m = -m
        elif len(key) == 2 and key.endswith('0'):
            l, m = int(key[0]), 0
        else:
            l, m = KLM[int(key)]
        h[(l, m)] = amp * np.asarray(A) * np.exp(sign * 1j * np.asarray(ph))
    if modes is not None:
        h = {k: v for k, v in h.items() if k in modes}
    return np.asarray(t), h


def fd_modes(row, modes=None, taper_cycles=2.0, rotate_peak=True):
    """As esw.fd_modes with the TEOB modes (slope from m1, m2, s1z, s2z)."""
    t, h = td_modes(row, modes)
    srow = np.r_[row[0], row[1], row[4], row[7]]
    orig = esw.td_modes
    try:
        esw.td_modes = lambda r_, m_=None: (t, h)
        M, ph22 = esw.fd_modes(srow, None, taper_cycles, rotate_peak)
    finally:
        esw.td_modes = orig
    if GCUT:   # TEOB-Dali l = 4 merger blow-ups (t5e_lpow.py: ~0.7% of waveforms, l4/l2 power 0.2-13 vs physical q99 0.014)
        P2, P4 = (np.abs(M[LL == 2]) ** 2).sum(), (np.abs(M[LL == 4]) ** 2).sum()
        if P4 > GCUT * P2:
            raise ValueError(f'l=4 glitch: P4/P2 = {P4 / P2:.3g}')
    return M, ph22


# ----------------------------------------------------------------------------- population, signals, pools (kind 'TP')
E_MAX = float(os.environ.get('E_MAX', 0.4)); EPROJ = esw.EPROJ
QMAX = float(os.environ.get('QMAX', 1)); QS = f'_q{QMAX:g}' if QMAX < 1 else ''   # targeted mass-ratio cut (cache names)
E_MIN = float(os.environ.get('E_MIN', 0)); QS += f'_emin{E_MIN:g}' if E_MIN > 0 else ''   # targeted eccentricity floor (cache names)


def draw_rows(ib, which, n, seed):
    """[m1, m2, s1(3), s2(3), e, ell]: masses from pfw.region_masses (POP env), isotropic spins |chi| ~ U(0, 0.99) (pfw.draw_spins),
    e ~ U(0, E_MAX) and mean anomaly ~ U(0, 2 pi) at F22."""
    rng = np.random.default_rng(seed)
    pool, _ = pfw.region_masses(ib, which)
    if QMAX < 1:   # targeted draws (env QMAX): only mass pairs with m2 / m1 < QMAX
        pool = pool[pool[:, 1] / pool[:, 0] < QMAX]
    p = pool[rng.choice(len(pool), n, replace=n > len(pool))]
    s = pfw.draw_spins(n, rng)
    return np.c_[p[:, :2], s.reshape(n, 6), rng.uniform(E_MIN, E_MAX, n), rng.uniform(0, 2 * np.pi, n)], rng


def _run(fn, args, ncores, ib, timeout=900):
    """fork pool map with a hang guard: results by index; tasks still missing after `timeout` s without progress are failures."""
    import multiprocessing as mp, time as _t
    out = [None] * len(args); t0 = _t.time()
    pl = mp.get_context('fork').Pool(ncores, initializer=init_worker, initargs=(ib,))
    it = pl.imap_unordered(fn, list(enumerate(args)), chunksize=1); done = 0
    try:
        while done < len(args):
            i, o = it.next(timeout=timeout); out[i] = o; done += 1
            if done % 500 == 0:
                print(f'[{_t.time() - t0:7.0f}s] {done}/{len(args)}', flush=True)
    except mp.TimeoutError:
        print('_run: no progress for', timeout, 's; missing', len(args) - done, 'tasks marked failed', flush=True)
    finally:
        pl.terminate()
    return out


def _sig_one(a):
    i, (row, ext) = a
    import time as _t
    t0 = _t.time()
    try:
        M, _ = fd_modes(row)
    except Exception:
        return i, None
    h = esw.strain(M, ext)[0]; s = np.sqrt(np.sum(np.abs(h) ** 2))
    return i, ((h / s).astype(np.complex64), s, _t.time() - t0)


def cached_signals(ib, which, n, seed, ncores=34):
    path = f"{EPROJ}/cache/sig_BBH_{ib}_{which}_TP{'_pop' if pfw.POP else ''}_e{E_MAX}_f{F22:g}{GS}{QS}_n{n}_s{seed}.npz"
    if os.path.exists(path):
        z = np.load(path); return z['W'], z['sigma'], z['rows'], z['ext']
    rows, rng = draw_rows(ib, which, n, seed); ext = fw.draw_extrinsic(n, rng)
    out = _run(_sig_one, list(zip(rows, ext)), ncores, ib)
    ok = np.array([o is not None for o in out])
    np.save(path[:-4] + '_failed_rows.npy', rows[~ok])
    print('cached_signals:', ok.sum(), 'ok,', (~ok).sum(), 'failed', flush=True)
    out = [o for o in out if o is not None]
    W = np.stack([o[0] for o in out]); sigma = np.array([o[1] for o in out]); tw = np.array([o[2] for o in out])
    np.savez(path, W=W, sigma=sigma, rows=rows[ok], ext=ext[ok], twf=tw, commit=COMMIT)
    return W, sigma, rows[ok], ext[ok]


_B = {}


def _zp_one(a):
    i, row = a
    try:
        M, _ = fd_modes(row)
    except Exception:
        return i, None
    return i, (M @ _B['BH']).astype(np.complex64)        # (42, K) coefficients on the basis


def zpool(ib, n, nz, seed, basisf, K, ncores=34):
    """n candidates x nz equally spaced mean anomalies (ell0 random per candidate) -> M (n, nz, 42, K) on the basis rows [:K]."""
    path = f"{EPROJ}/cache/zpool_BBH_{ib}_TP{'_pop' if pfw.POP else ''}_e{E_MAX}_f{F22:g}{GS}{QS}_nc{n}_z{nz}_K{K}_s{seed}.npz"
    rows, _ = draw_rows(ib, 'train', n, seed)
    jobs = [np.r_[r[:9], (r[9] + 2 * np.pi * k / nz) % (2 * np.pi)] for r in rows for k in range(nz)]
    _B['BH'] = np.ascontiguousarray(np.load(basisf)['B'][:K].conj().T)
    out = _run(_zp_one, jobs, ncores, ib)
    ok = np.array([o is not None for o in out]).reshape(n, nz).all(1)
    M = np.zeros((ok.sum(), nz, 42, K), np.complex64); j = 0
    for c in range(n):
        if ok[c]:
            M[j] = np.stack([out[c * nz + k] for k in range(nz)]); j += 1
    print('zpool:', ok.sum(), 'of', n, 'candidates complete', flush=True)
    np.savez(path, M=M, rows=rows[ok], failed_rows=rows[~ok], commit=COMMIT, basisf=basisf)
    return path


def align_chain(Mz, B, f, tmax=8e-3, dt=2.5e-4, nd=360):
    """Continuity alignment along the anomaly grid: for each candidate, anomaly k is time-shifted and rotated about z (h_lm -> h_lm
    e^{-imd}) to maximize the orientation-independent overlap sum_rows <M_k, M_{k-1}> with the already aligned anomaly k-1 (replaces
    the per-anomaly canonical |h22|-peak alignment, which jumps by several ms between anomalies for eccentric precessing signals, and
    the odd-m sign fix). Mz (n, NZ, 42, K) coefficients on basis rows B[:K] (grid f). Returns aligned copy and the (dt, d) per step."""
    n, NZ, R, K = Mz.shape; taus = np.arange(-tmax, tmax + 1e-12, dt)
    S = np.stack([(B[:K] * np.exp(2j * np.pi * f * t)[None]) @ B[:K].conj().T for t in taus]).astype(np.complex64)   # (T, K, K)
    nu = (esw.SGN * esw.M_OF).astype(int); dg = 2 * np.pi * np.arange(nd) / nd; E_ = np.exp(1j * np.outer(np.arange(-4, 5), dg))   # (9, nd)
    out = Mz.astype(np.complex64).copy(); par = np.zeros((n, NZ, 2))
    for i in range(n):
        for k in range(1, NZ):
            X = out[i, k]; P = out[i, k - 1]
            Y = np.matmul(X[None], S)                                           # (T, 42, K) shifted (BLAS)
            g = (Y * P.conj()[None]).sum(2)                                     # (T, 42)
            gn = np.zeros((len(taus), 9), complex)
            for v in range(-4, 5):
                gn[:, v + 4] = g[:, nu == v].sum(1)
            O = np.abs(gn @ E_)                                                 # (T, nd)
            it, idd = np.unravel_index(np.argmax(O), O.shape); d = dg[idd]
            out[i, k] = Y[it] * np.exp(1j * nu * d)[:, None]; par[i, k] = taus[it], d
    return out, par
