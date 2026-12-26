"""NSBH scaling ladder (Ladder A): precessing NSBH with higher modes, single detector, Gaussian noise (O4a ASD).

Independent of the BBH banks: own frequency band [F_LOW, F_MAX], whitening 1/ASD, linear-free time convention
from a weighted linear fit of the aligned (2,2) phase. Grid as fwsvd: rfftfreq(2^18, 1/2048) (128 s, df = 1/128 Hz).
Patch: chirp mass in [MC0, MC0 + MCW], m2 ~ U(1.2, 2.0) (NS), m1 from (Mc, m2); BH spin isotropic |chi1| ~ U(0, 0.99),
NS spin isotropic |chi2| ~ U(0, 0.05); spins defined at F_REF = 20 Hz for every rung (same physical population).
Kinds: P   precessing, modes (2,±2),(2,±1),(3,±3),(3,±2),(4,±4) in the co-precessing frame (XPHM, PrecVersion 300)
       P22 precessing, co-precessing (2,±2) only
       Z   aligned control (in-plane spins zeroed), all modes;   Z22 aligned (2,2) only
Env: FLOW (Hz, default 20), MC0 (2.40), MCW (0.02)."""
from __future__ import annotations
import os, sys
import numpy as np

sys.path.insert(0, '@RUNS@/scripts')
import fwsvd as fw  # noqa: E402  (draw_extrinsic, svd_basis, shifted_coeffs, projection_effectualness)

NPROJ = '@RUNS@/nsbh'
FFTSIZE, DT = 2 ** 18, 1 / 2048
F_LOW = float(os.environ.get('FLOW', 20)); F_MAX = 1000.0; F_REF = 20.0; PREC_VERSION = 300
MC0 = float(os.environ.get('MC0', 2.40)); MCW = float(os.environ.get('MCW', 0.02))
M2_LO, M2_HI, CHI1, CHI2 = 1.2, 2.0, 0.99, 0.05
DF = 1 / (FFTSIZE * DT)
I0, I1 = int(np.ceil(F_LOW / DF)), int(F_MAX / DF) + 1
F = np.arange(I0, I1) * DF
_asd = np.load('@IAS_BANKS@/Multibanks/asd.npy')
WT = 1 / np.interp(F, _asd[:, 0], _asd[:, 1])
WT /= WT.max()


def tag():
    return f'f{int(F_LOW)}_mc{MC0:.3f}_w{MCW:.4f}'


def m1_from(mc, m2):
    """Solve Mc = (m1 m2)^(3/5) / (m1 + m2)^(1/5) for m1 (vectorized Newton)."""
    m1 = np.full_like(mc, 7.0)
    for _ in range(50):
        g = (m1 * m2) ** 0.6 / (m1 + m2) ** 0.2 - mc
        dg = (m1 * m2) ** 0.6 / (m1 + m2) ** 0.2 * (0.6 / m1 - 0.2 / (m1 + m2))
        m1 = m1 - g / dg
    return m1


def draw_params(n, seed, kind):
    rng = np.random.default_rng(seed)
    mc = rng.uniform(MC0, MC0 + MCW, n); m2 = rng.uniform(M2_LO, M2_HI, n); m1 = m1_from(mc, m2)
    s = np.zeros((n, 2, 3))
    for i, cmax in ((0, CHI1), (1, CHI2)):
        v = rng.standard_normal((n, 3)); v /= np.linalg.norm(v, axis=1, keepdims=True)
        s[:, i] = v * rng.uniform(0, cmax, (n, 1))
    if kind.startswith('Z'):
        s[:, :, :2] = 0
    return np.c_[m1, m2, s.reshape(n, 6)], rng


_G = {}


def init_worker():
    os.environ['OMP_NUM_THREADS'] = '1'
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(1)
    except Exception:
        pass
    import lal, lalsimulation as ls
    _G.update(lal=lal, ls=ls, xp=ls.GetApproximantFromString('IMRPhenomXPHM'),
              xas=ls.GetApproximantFromString('IMRPhenomXAS'))


def _lal_dict(only22):
    lal, ls = _G['lal'], _G['ls']
    p = lal.CreateDict()
    ls.SimInspiralWaveformParamsInsertPhenomXPrecVersion(p, PREC_VERSION)
    if only22:
        ma = ls.SimInspiralCreateModeArray()
        ls.SimInspiralModeArrayActivateMode(ma, 2, 2); ls.SimInspiralModeArrayActivateMode(ma, 2, -2)
        ls.SimInspiralWaveformParamsInsertModeArray(p, ma)
    return p


def slope(row):
    """d(phase)/df of the |h| wt-weighted linear fit to the aligned (2,2) phase (XAS, face-on h+)."""
    key = (float(row[0]), float(row[1]), float(row[4]), float(row[7]))
    if _G.get('slope_key') == key:
        return _G['slope']
    lal, ls = _G['lal'], _G['ls']
    hp, _ = ls.SimInspiralChooseFDWaveform(row[0] * lal.MSUN_SI, row[1] * lal.MSUN_SI, 0, 0, row[4], 0, 0, row[7],
                                          1e6 * lal.PC_SI, 0., 0., 0., 0., 0., DF, F_LOW, F_MAX, F_REF,
                                          lal.CreateDict(), _G['xas'])
    h = hp.data.data[I0:I1]; a = np.abs(h) * WT; m = a > a.max() * 1e-3
    ph = np.unwrap(np.angle(h[m]))
    sl = np.polyfit(F[m], ph, 1, w=a[m])[0]
    _G['slope'], _G['slope_key'] = sl, key
    return sl


def polarizations(row, iota, phi_ref, kind):
    lal, ls = _G['lal'], _G['ls']
    hp, hc = ls.SimInspiralChooseFDWaveform(row[0] * lal.MSUN_SI, row[1] * lal.MSUN_SI, *row[2:8], 1e6 * lal.PC_SI,
                                            iota, phi_ref, 0., 0., 0., DF, F_LOW, F_MAX, F_REF,
                                            _lal_dict(kind.endswith('22')), _G['xp'])
    sh = WT * np.exp(-1j * slope(row) * F)
    return hp.data.data[I0:I1] * sh, hc.data.data[I0:I1] * sh


def _sig_one(args):
    row, e, kind = args
    hp, hc = polarizations(row, e[0], e[1], kind)
    h = e[2] * hp + e[3] * hc; s = np.sqrt(np.sum(np.abs(h) ** 2))
    return (h / s).astype(np.complex64), s


def cached_signals(which, n, seed, kind, ncores=None):
    path = f'{NPROJ}/cache/sig_{tag()}_{kind}_{which}_n{n}_s{seed}.npz'
    if os.path.exists(path):
        z = np.load(path); return z['W'], z['sigma'], z['rows'], z['ext']
    rows, rng = draw_params(n, seed, kind)
    ext = fw.draw_extrinsic(n, rng)
    import multiprocessing as mp
    with mp.get_context('fork').Pool(ncores or int(os.environ.get('NCORES', 48)), initializer=init_worker) as pl:
        out = pl.map(_sig_one, [(r, e, kind) for r, e in zip(rows, ext)], chunksize=4)
    W = np.stack([o[0] for o in out]); sigma = np.array([o[1] for o in out])
    np.savez(path, W=W, sigma=sigma, rows=rows, ext=ext)
    return W, sigma, rows, ext


def a22_bank(MM=0.97):
    """(row source, indices) of the aligned (2,2) bank templates: the n4b bank file if it exists (large-pool bank,
    rows in bank order), else the n4 bank indices into the 60k Z22 pool (seed 44)."""
    from npzmm import npz_memmap
    p = f'{NPROJ}/cache/sig_{tag()}_Z22_bank_MM{MM}.npz'
    b = np.sort(np.load(f'{NPROJ}/results/n4_bank_{tag()}_MM{MM}.npy'))
    if os.path.exists(p):
        return npz_memmap(p, 'W'), b
    return npz_memmap(f'{NPROJ}/cache/sig_{tag()}_Z22_pool_n60000_s44.npz', 'W'), b
