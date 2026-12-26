"""Precessing signals with higher harmonics, whitened and aligned in time (Sec. II A).

All signals are frequency-domain vectors on the frequencies f = 15-512 Hz of a 128 s segment, divided by the amplitude
spectral density of the detector (whitened) and, unless noted, normalized to unit length.  The overlap of a normalized
template with whitened data is then its complex matched-filter SNR.

Intrinsic parameters theta: rows [m1, m2, s1x, s1y, s1z, s2x, s2y, s2z] (detector-frame solar masses; dimensionless spins
at 15 Hz in the frame of the orbital angular momentum).
Extrinsic parameters epsilon: rows [iota, phi_ref, F_plus, F_cross].
"""
import warnings
from pathlib import Path
import numpy as np
warnings.filterwarnings('ignore', 'Wswiglal-redir-stdio')         # harmless message of lal in notebooks
import lal
import lalsimulation as ls

INPUTS = Path(__file__).resolve().parents[1] / 'data' / 'inputs'
N_SAMPLES, DT = 2 ** 18, 1 / 2048            # one data segment: 128 s at 2048 Hz
F_REF = 15.0                                 # Hz; reference frequency of the spins, and lower cutoff of the band
PREC_VERSION = 300                           # IMRPhenomXPHM with numerically integrated spin precession
MODES = [(l, m) for l in (2, 3, 4) for m in range(-l, l + 1)]        # 21 inertial-frame harmonics

_d = np.load(INPUTS / 'detector.npz')
I0 = int(_d['i0'])                           # index of the first frequency of the band in the FFT of a segment
WHITENING = _d['whitening']                  # 1 / ASD (LIGO O4a), smoothed at narrow spectral lines
FREQS = (I0 + np.arange(len(WHITENING))) / (N_SAMPLES * DT)


# ------------------------------------------------------------------------------------------------- parameters
def draw_spins(n, rng, chi_max=0.99):
    """Isotropic spin directions, magnitudes uniform in [0, chi_max]; shape (n, 6)."""
    v = rng.standard_normal((n, 2, 3))
    v /= np.linalg.norm(v, axis=2, keepdims=True)
    return (v * rng.uniform(0, chi_max, (n, 2, 1))).reshape(n, 6)


def draw_intrinsic(masses, n, rng):
    """n binaries with masses drawn from the rows of `masses` and isotropic spins."""
    m = masses[rng.choice(len(masses), n, replace=n > len(masses)), :2]
    return np.c_[m, draw_spins(n, rng)]


def draw_extrinsic(n, rng):
    """Isotropic orientation and sky location, uniform polarization angle: rows [iota, phi_ref, F_plus, F_cross]."""
    iota = np.arccos(rng.uniform(-1, 1, n)); phi_ref = rng.uniform(0, 2 * np.pi, n)
    cos_theta = rng.uniform(-1, 1, n); phi = rng.uniform(0, 2 * np.pi, n); psi = rng.uniform(0, np.pi, n)
    a = 0.5 * (1 + cos_theta ** 2) * np.cos(2 * phi); b = cos_theta * np.sin(2 * phi)
    return np.c_[iota, phi_ref, a * np.cos(2 * psi) - b * np.sin(2 * psi), a * np.sin(2 * psi) + b * np.cos(2 * psi)]


# ------------------------------------------------------------------------------------------------- waveforms
def arrival_time(m1, m2, s1z, s2z, region):
    """Slope of the linear fit to the phase of the aligned-spin (2,2) waveform [rad/Hz].

    Removing this slope aligns all signals in time, so that few SVD vectors describe them.  It depends only on theta:
    all orientations of one binary are shifted by the same amount, which keeps the signal linear in kappa(epsilon).
    """
    pars = lal.CreateDict()
    modes = ls.SimInspiralCreateModeArray(); ls.SimInspiralModeArrayActivateMode(modes, 2, 2)
    ls.SimInspiralWaveformParamsInsertModeArray(pars, modes)
    ls.SimInspiralWaveformParamsInsertPhenomXPrecVersion(pars, 102)
    f = lal.CreateREAL8Sequence(len(region.f_unwrap)); f.data = region.f_unwrap
    hp, _ = ls.SimInspiralChooseFDWaveformSequence(0., m1 * lal.MSUN_SI, m2 * lal.MSUN_SI, 0., 0., s1z, 0., 0., s2z, 50.,
                                                   1e6 * lal.PC_SI, 1.0, pars, ls.IMRPhenomXAS, f)
    phase = np.interp(region.f_fit, region.f_unwrap, np.unwrap(np.angle(hp.data.data)))
    return np.polyfit(region.f_fit, phase, 1, w=region.w_fit)[0]


def polarizations(theta, iota, phi_ref, slope):
    """Whitened h_plus, h_cross of IMRPhenomXPHM at 1 Mpc, shifted in time by `slope` (see arrival_time)."""
    pars = lal.CreateDict(); ls.SimInspiralWaveformParamsInsertPhenomXPrecVersion(pars, PREC_VERSION)
    hp, hc = ls.SimInspiralChooseFDWaveform(theta[0] * lal.MSUN_SI, theta[1] * lal.MSUN_SI, *theta[2:8], 1e6 * lal.PC_SI,
                                            iota, phi_ref, 0., 0., 0., FREQS[1] - FREQS[0], F_REF, FREQS[-1], F_REF, pars,
                                            ls.IMRPhenomXPHM)
    s = WHITENING * np.exp(-1j * slope * FREQS); band = slice(I0, I0 + len(FREQS))
    return hp.data.data[band] * s, hc.data.data[band] * s


def signal(theta, epsilon, region):
    """Unit-norm signal s = F_plus h_plus + F_cross h_cross and its optimal SNR at 1 Mpc (up to a constant)."""
    hp, hc = polarizations(theta, epsilon[0], epsilon[1], arrival_time(theta[0], theta[1], theta[4], theta[7], region))
    s = epsilon[2] * hp + epsilon[3] * hc
    norm = np.linalg.norm(s)
    return (s / norm).astype(np.complex64), norm


# ------------------------------------------------------------------------------------------------- mode decomposition
def spherical_harmonics(iota, phi_ref):
    """Spin-weighted harmonics -2Y_lm(iota, pi/2 - phi_ref) for the 21 modes; shape (n, 21)."""
    return np.array([[lal.SpinWeightedSphericalHarmonic(float(i), float(np.pi / 2 - p), -2, l, m) for l, m in MODES]
                     for i, p in zip(np.atleast_1d(iota), np.atleast_1d(phi_ref))])


def kappa(epsilon):
    """The 42 coefficients kappa_alpha(epsilon) of Eq. (2); shape (n, 42)."""
    Y = spherical_harmonics(epsilon[:, 0], epsilon[:, 1]); F = (epsilon[:, 2] + 1j * epsilon[:, 3])[:, None]
    return np.c_[0.5 * F * Y, 0.5 * F.conj() * Y.conj()]


def mode_vectors(hp, hc, iota, phi_ref):
    """The 42 mode vectors M_alpha(theta) of Eq. (2) from the polarizations at >= 21 orientations.

    The model returns polarizations, h_plus - i h_cross = sum_lm Y_lm h_lm (Eq. B2, App. B).  Solving this linear system over a fixed set of
    orientations gives the mode vectors exactly.  hp, hc: (n_orientations, n_frequencies or n_basis).
    """
    Y = spherical_harmonics(iota, phi_ref)
    return np.concatenate([np.linalg.pinv(Y) @ (hp - 1j * hc), np.linalg.pinv(Y.conj()) @ (hp + 1j * hc)])
