"""Eccentric aligned-spin extension (SEOBNRv5EHM via pyseobnr) of the precessing mode-subspace machinery.

Run with python (o4_agents site-packages + pyseobnr). Single detector, O4a whitening of BBH_ib bank,
project frequency grid (rfftfreq(2^18, 1/2048), bins band(ib)), same 42-dim inertial-frame mode decomposition as pmsl:
   s = c(e) . M,  M = [A_lm ; B_lm],  A_lm(f) = H_lm(f),  B_lm(f) = conj(H_lm(-f)),  f > 0,
where H_lm is the Fourier transform of the TD mode h_lm (h+ - i hx = sum Y_lm h_lm).
Eccentricity e and mean anomaly ell are defined at the start frequency F22 (orbit-averaged (2,2) frequency, EccIC=1).
Alignment ('canonical'): each mode set is shifted so that |h22| peaks at t = 0 (sub-sample) and rotated about the
orbital axis (h_lm -> h_lm e^{-i m d}) so that arg h22 = 0 at the peak; then the project's linear-free slope
(IMRPhenomXAS (2,2), from m1, m2, s1z, s2z) is applied as in pfw. Time and overall rotation are search-maximized /
marginalized (phi_ref), so this costs nothing physically.
"""
from __future__ import annotations

import os
import sys
import warnings
import logging

import numpy as np

sys.path.insert(0, '@RUNS@/precessing/scripts')
import pfw  # noqa: E402
import pmsl  # noqa: E402

fw = pfw.fw
tbb = pfw.tbb
EPROJ = '@RUNS@/ecc'
F22 = float(os.environ.get('F22', 10.0))
IB = int(os.environ.get('IB', 4))                      # bank region (BBH_IB)
BS = '' if IB == 4 else f'_BBH{IB}'                    # results-name suffix (none for BBH_4)
E_MAX = float(os.environ.get('E_MAX', 0.4))
LM = pmsl.LM
LMI = {lm: i for i, lm in enumerate(LM)}
WRAP_ADD = os.environ.get('WRAP_ADD', '1') == '1'
_G = {}
warnings.filterwarnings('ignore')
logging.getLogger('pyseobnr').setLevel(logging.ERROR)
for _n in list(logging.root.manager.loggerDict):
    if _n.startswith('pyseobnr'):
        logging.getLogger(_n).setLevel(logging.ERROR)


def init_worker(ib=4):
    os.environ['OMP_NUM_THREADS'] = '1'
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(1)
    except Exception:
        pass
    fw._init_worker(ib, 0)
    _G.update(fw._G)
    logging.disable(logging.WARNING)


def _slope(row):
    key = (float(row[0]), float(row[1]), float(row[2]), float(row[3]))
    if _G.get('slope_key') != key:
        d = dict(tbb.DEFAULT_PAR_DIC); d.update(m1=key[0], m2=key[1], s1z=key[2], s2z=key[3], iota=1.0)
        _G['slope'] = fw.linear_free_slope(_G['bank'], d); _G['slope_key'] = key
    return _G['slope']


def td_modes(row, modes=None):
    """row = [m1, m2, s1z, s2z, e, ell] -> (t, dict of complex TD modes) at 1 Mpc, dt = fw.DT."""
    from pyseobnr.generate_waveform import GenerateWaveform
    p = dict(mass1=float(row[0]), mass2=float(row[1]), spin1z=float(row[2]), spin2z=float(row[3]),
             eccentricity=float(row[4]), mean_anomaly=float(row[5]) % (2 * np.pi), radial_anomaly_type='mean_anomaly',
             f22_start=F22, f_ref=F22, deltaT=fw.DT, approximant='SEOBNRv5EHM', postadiabatic=False,
             distance=1.0, inclination=0.0, phi_ref=0.0)
    if modes is not None:
        p['mode_array'] = modes
    t, h = GenerateWaveform(p).generate_td_modes()
    return np.asarray(t), h


def _peak(t, h22):
    a = np.abs(h22); i = int(np.argmax(a[1:-1])) + 1
    y0, y1, y2 = a[i - 1], a[i], a[i + 1]
    den = y0 - 2 * y1 + y2
    d = 0.5 * (y0 - y2) / den if den != 0 else 0.0
    tp = t[i] + d * (t[1] - t[0])
    # complex value at the peak by quadratic interpolation of re/im
    c = h22[i - 1:i + 2]
    hp = c[1] + 0.5 * d * (c[2] - c[0]) + 0.5 * d * d * (c[2] - 2 * c[1] + c[0])
    return tp, np.angle(hp)


def fd_modes(row, modes=None, taper_cycles=2.0, rotate_peak=True):
    """Whitened, peak-time-aligned, linear-free-shifted mode vectors M (42, L) complex128 at 1 Mpc on _G['f'],
    and arg h22 at the peak (ph22). rotate_peak: also rotate so that arg h22(peak) = 0 (branch d = ph22/2 in
    (-pi/2, pi/2]; along a 1-d family use rotate(M, d) with an unwrapped d instead)."""
    t, h = td_modes(row, modes)
    N, dt = fw.FFTSIZE, fw.DT
    f, wt = _G['f'], _G['wt']
    i0 = int(round(f[0] * N * dt)); L = len(f)
    tp, ph22 = _peak(t, h[(2, 2)])
    # Planck-like (cosine) taper of the start over taper_cycles of the starting (2,2) period
    nt = len(t); ntap = min(int(taper_cycles / F22 / dt), nt // 3)
    win = np.ones(nt)
    if ntap > 1:
        win[:ntap] = 0.5 * (1 - np.cos(np.pi * np.arange(ntap) / ntap))
    n0 = int(np.round(t[0] / dt))                       # sample index of t[0] (t ~ k dt)
    idx = (n0 + np.arange(nt)) % N
    shift = np.exp(2j * np.pi * f * tp) * np.exp(-1j * _slope(row) * f)   # move peak to t=0, then linear-free
    # residual sub-sample offset between t grid and k dt
    off = t[0] - n0 * dt
    shift = shift * np.exp(-2j * np.pi * f * off)
    M = np.zeros((42, L), np.complex128)
    buf = np.zeros(N, np.complex128)
    for (l, m), hlm in h.items():
        if l > 4:
            continue
        buf[:] = 0
        if nt > N and WRAP_ADD:                 # signal longer than the 128 s buffer: FD samples = time-aliased SUM
            np.add.at(buf, idx, hlm * win)      # (2026-12-22; before, the earliest nt - N samples were overwritten)
        else:
            buf[idx] = hlm * win
        X = np.fft.fft(buf) * dt
        A = X[i0:i0 + L]
        Bm = np.conj(X[(N - (i0 + np.arange(L))) % N])
        M[LMI[(l, m)]] = A * wt * shift
        M[21 + LMI[(l, m)]] = Bm * wt * shift
    if rotate_peak:
        M = rotate(M, ph22 / 2)
    return M, ph22


M_OF = np.array([m for (l, m) in LM] * 2)
SGN = np.r_[-np.ones(21), np.ones(21)]


def rotate(M, d):
    """Rotation about the orbital axis h_lm -> h_lm e^{-i m d}: A_lm -> A_lm e^{-imd}, B_lm -> B_lm e^{+imd}."""
    return M * np.exp(1j * SGN * M_OF * d)[:, None]


def strain(M, ext):
    """ext rows [iota, phi_ref, F+, Fx] -> strains (n, L)."""
    return pmsl.ext_coeffs(np.atleast_2d(ext)) @ M


# ----------------------------------------------------------------------------- populations and cached signals
KIND_MODES = {'E': None, 'CHM': None, 'C22': [(2, 2)], 'H': None}  # E: eccentric HM; CHM: e=0 HM; C22: e=0 (2,2) only
H_RANGE = (float(os.environ.get('H_LO', 0.3)), float(os.environ.get('H_HI', 0.5)))   # H: high-e eccentric HM, e ~ U(H_RANGE)


def draw_rows(ib, which, n, seed, kind):
    """rows [m1, m2, s1z, s2z, e, ell]: masses/aligned spins from pfw.region_masses (POP env), e ~ U(0, E_MAX) for
    kind 'E' (0 otherwise), mean anomaly ~ U(0, 2 pi)."""
    rng = np.random.default_rng(seed)
    pool, _ = pfw.region_masses(ib, which)
    p = pool[rng.choice(len(pool), n, replace=n > len(pool))]
    e = rng.uniform(0, E_MAX, n) if kind == 'E' else (rng.uniform(*H_RANGE, n) if kind == 'H' else np.zeros(n))
    ell = rng.uniform(0, 2 * np.pi, n)
    return np.c_[p[:, :4], e, ell], rng


def _sig_one(args):
    row, ext, kind = args
    try:
        M, _ = fd_modes(row, KIND_MODES[kind])
    except Exception:
        return None
    h = strain(M, ext)[0]
    s = np.sqrt(np.sum(np.abs(h) ** 2))
    return (h / s).astype(np.complex64), s


def cached_signals(ib, which, n, seed, kind, ncores=50):
    path = f"{EPROJ}/cache/sig_BBH_{ib}_{which}_{kind}{'_pop' if pfw.POP else ''}_e{E_MAX}_f{F22:g}_n{n}_s{seed}.npz"
    if os.path.exists(path):
        z = np.load(path)
        return z['W'], z['sigma'], z['rows'], z['ext']
    rows, rng = draw_rows(ib, which, n, seed, kind)
    ext = fw.draw_extrinsic(n, rng)
    import multiprocessing as mp
    with mp.get_context('fork').Pool(ncores, initializer=init_worker, initargs=(ib,)) as pl:
        out = pl.map(_sig_one, [(r, e, kind) for r, e in zip(rows, ext)], chunksize=4)
    ok = np.array([o is not None for o in out])
    if not ok.all():
        print('cached_signals: dropped', (~ok).sum(), 'failed waveforms', flush=True)
    out = [o for o in out if o is not None]
    W = np.stack([o[0] for o in out]); sigma = np.array([o[1] for o in out])
    np.savez(path, W=W, sigma=sigma, rows=rows[ok], ext=ext[ok])
    return W, sigma, rows[ok], ext[ok]


def cached_basis(ib, n, seed, kmax, kind):
    """SVD basis trained on bank-coverage samples (POP=0) of the given kind."""
    path = f"{EPROJ}/cache/basis_BBH_{ib}_{kind}_e{E_MAX}_f{F22:g}_n{n}_s{seed}_k{kmax}.npz"
    if os.path.exists(path):
        z = np.load(path)
        return z['B'], z['lam']
    pop0, pfw.POP = pfw.POP, False
    try:
        W, _, _, _ = cached_signals(ib, 'train', n, seed, kind)
    finally:
        pfw.POP = pop0
    B, lam = fw.svd_basis(W, kmax)
    np.savez(path, B=B, lam=lam)
    return B, lam
