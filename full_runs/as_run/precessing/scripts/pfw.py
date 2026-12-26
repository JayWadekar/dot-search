"""Precessing extension of fwsvd (single detector, Gaussian noise, whitened unit-norm signals).

Region: a production bank index ib (default 7 = high mass), union of its sub-banks, q = m2/m1 > Q_MIN.
Masses from the bank's own training / test sets; spins isotropic in direction, |chi| ~ U(0, CHI_MAX),
defined at F_REF in the L0 frame. Waveform IMRPhenomXPHM, PrecVersion 300 (numerical SpinTaylor angles;
best behaved for transitional precession), default mode content ((2,±2),(2,±1),(3,±3),(3,±2),(4,±4) in
the co-precessing frame). Extrinsic: isotropic inclination / sky, uniform polarization, uniform phi_ref.
Time convention as fwsvd: linear-free slope of the (2,2) aligned phase built from (m1, m2, chi1z, chi2z)
only, so all orientations of one intrinsic point share the same time shift.
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, '@RUNS@/scripts')
import fwsvd as fw  # noqa: E402
from fwsvd import tbb  # noqa: E402

PPROJ = '@RUNS@/precessing'
Q_MIN, CHI_MAX, F_REF, PREC_VERSION = 0.2, 0.99, 15.0, 300


POP = os.environ.get('POP', '0') == '1'      # astrophysical population samples (Template_prior) instead of bank coverage
POP_FILE = '@IAS_BANKS@/Template_prior/samples_info_1.0e+06.npz'


def region_masses(ib, which):
    """(m1, m2, s1z, s2z) rows of all sub-banks of BBH_ib with q > Q_MIN, and their sub-bank label.
    POP=1: the astrophysical population samples of arXiv:2310.15233 (M^-2, flat q, flat chi_eff) assigned to
    bank ib; even indices are 'train', odd 'test'."""
    if POP:
        z = np.load(POP_FILE, allow_pickle=True)
        p, b, sb = z['input_pars'], z['bank_ids'], z['subbank_ids']
        idx = np.nonzero((b == ib) & (p[:, 1] / p[:, 0] > Q_MIN))[0]
        idx = idx[0::2] if which == 'train' else idx[1::2]
        return p[idx, :4], sb[idx]
    rows, lab = [], []
    isb = 0
    while os.path.exists(f"{fw.TBP.DIR}/BBH_{ib}/bank_{isb}/metadata.json"):
        p = fw.subbank_params(ib, isb, which)
        p = p[p[:, 1] / p[:, 0] > Q_MIN]
        rows.append(p); lab.append(np.full(len(p), isb)); isb += 1
    return np.concatenate(rows), np.concatenate(lab)


def draw_spins(n, rng, chi_max=CHI_MAX):
    v = rng.standard_normal((n, 2, 3))
    v /= np.linalg.norm(v, axis=2, keepdims=True)
    return v * rng.uniform(0, chi_max, (n, 2, 1))


def chi_p(m1, m2, s):
    """Standard chi_p (Schmidt et al. 2015) from spins at F_REF; m1 >= m2."""
    q = m2 / m1
    a1 = np.hypot(s[:, 0, 0], s[:, 0, 1]); a2 = np.hypot(s[:, 1, 0], s[:, 1, 1])
    return np.maximum(a1, (4 * q + 3) / (4 + 3 * q) * q * a2)


def chi_eff(m1, m2, s):
    return (m1 * s[:, 0, 2] + m2 * s[:, 1, 2]) / (m1 + m2)


def draw_params(ib, which, n, seed, precessing=True):
    """Intrinsic rows [m1, m2, s1x, s1y, s1z, s2x, s2y, s2z].
    precessing=True: isotropic spins. False: aligned control with the bank's own (s1z, s2z).
    'Z': aligned control with the z-components of the same isotropic draws (in-plane spins zeroed)."""
    rng = np.random.default_rng(seed)
    pool, _ = region_masses(ib, which)
    p = pool[rng.choice(len(pool), n, replace=n > len(pool))]
    if precessing is True or precessing == 'Z':
        s = draw_spins(n, rng)
        if precessing == 'Z':
            s[:, :, :2] = 0
    else:
        s = np.zeros((n, 2, 3)); s[:, 0, 2] = p[:, 2]; s[:, 1, 2] = p[:, 3]
    return np.c_[p[:, :2], s.reshape(n, 6)], rng


# ----------------------------------------------------------------------------- waveforms
_G = {}


def init_worker(ib):
    fw._init_worker(ib, 0)
    _G.update(fw._G)
    import lal, lalsimulation as ls
    _G.update(lal=lal, ls=ls, apx=ls.GetApproximantFromString('IMRPhenomXPHM'))


def polarizations(row, iota, phi_ref):
    """Whitened, linear-free-shifted h+, hx on the band f = _G['f'] (physical units, 1 Mpc)."""
    lal, ls = _G['lal'], _G['ls']
    f, wt, bank = _G['f'], _G['wt'], _G['bank']
    df = f[1] - f[0]
    p = lal.CreateDict()
    ls.SimInspiralWaveformParamsInsertPhenomXPrecVersion(p, PREC_VERSION)
    hp, hc = ls.SimInspiralChooseFDWaveform(row[0] * lal.MSUN_SI, row[1] * lal.MSUN_SI, *row[2:8],
                                            1e6 * lal.PC_SI, iota, phi_ref, 0., 0., 0., df, fw.F_MIN,
                                            f[-1], F_REF, p, _G['apx'])
    i0 = int(round(f[0] / df))
    hp = hp.data.data[i0:i0 + len(f)]; hc = hc.data.data[i0:i0 + len(f)]
    key = (float(row[0]), float(row[1]), float(row[4]), float(row[7]))
    if _G.get('slope_key') != key:
        d = dict(tbb.DEFAULT_PAR_DIC); d.update(m1=key[0], m2=key[1], s1z=key[2], s2z=key[3], iota=1.0)
        _G['slope'] = fw.linear_free_slope(bank, d); _G['slope_key'] = key
    sh = wt * np.exp(-1j * _G['slope'] * f)
    return hp * sh, hc * sh


def _sig_one(args):
    row, e = args
    hp, hc = polarizations(row, e[0], e[1])
    h = e[2] * hp + e[3] * hc
    s = np.sqrt(np.sum(np.abs(h) ** 2))
    return (h / s).astype(np.complex64), s


def cached_signals(ib, which, n, seed, precessing=True, ncores=60):
    tag = 'Z' if precessing == 'Z' else ('P' if precessing else 'A')
    path = f"{PPROJ}/cache/sig_BBH_{ib}_{which}_{tag}{'_pop' if POP else ''}_n{n}_s{seed}.npz"
    if os.path.exists(path):
        z = np.load(path)
        return z['W'], z['sigma'], z['rows'], z['ext']
    rows, rng = draw_params(ib, which, n, seed, precessing)
    ext = fw.draw_extrinsic(n, rng)
    import multiprocessing as mp
    with mp.get_context('fork').Pool(ncores, initializer=init_worker, initargs=(ib,)) as pl:
        out = pl.map(_sig_one, list(zip(rows, ext)), chunksize=8)
    W = np.stack([o[0] for o in out]); sigma = np.array([o[1] for o in out])
    np.savez(path, W=W, sigma=sigma, rows=rows, ext=ext)
    return W, sigma, rows, ext


def cached_basis(ib, n, seed, kmax, precessing=True):
    tag = 'Z' if precessing == 'Z' else ('P' if precessing else 'A')
    path = f"{PPROJ}/cache/basis_BBH_{ib}_{tag}_n{n}_s{seed}_k{kmax}.npz"
    if os.path.exists(path):
        z = np.load(path)
        return z['B'], z['lam']
    global POP
    pop0, POP = POP, False          # the basis is always trained on bank-coverage samples
    try:
        W, _, _, _ = cached_signals(ib, 'train', n, seed, precessing)
    finally:
        POP = pop0
    B, lam = fw.svd_basis(W, kmax)
    np.savez(path, B=B, lam=lam)
    return B, lam
