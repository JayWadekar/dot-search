"""Simulated noise and injections, matched filtering, and the signal-consistency test (Sec. IV A and App. E)."""
import numpy as np
import scipy.fft as sfft
from . import waveforms as wf

BIN = 256                                    # samples per background bin (0.125 s)
WINDOW = np.arange(-40, 41) * wf.DT          # times around the arrival at which the statistic of an injection is searched


def noise(seed):
    """White Gaussian noise in the band, with <|n_f|^2> = 2: |<n|b>|^2 of a unit-norm filter b then follows a chi^2
    distribution with two degrees of freedom, as the squared SNR."""
    rng = np.random.default_rng(seed); n = len(wf.FREQS)
    return (rng.standard_normal(n) + 1j * rng.standard_normal(n)).astype(np.complex64)


def matched_filter(d, filters, workers=8):
    """<filter|d>(t) at all 2^18 samples of a segment, with one FFT per filter: (n_filters, time)."""
    X = np.zeros((len(filters), wf.N_SAMPLES), np.complex64)
    X[:, wf.I0:wf.I0 + len(wf.FREQS)] = d * filters.conj()
    return sfft.ifft(X, axis=1, workers=workers, overwrite_x=True) * wf.N_SAMPLES


def matched_filter_near(d, filters):
    """<filter|d>(t) only at the 81 samples around an injection, by direct products: (81, n_filters)."""
    return (filters @ (_PHASES * d).conj().T).conj().T


_PHASES = np.exp(2j * np.pi * np.outer(WINDOW, wf.FREQS)).astype(np.complex64)


class Injections:
    """Signals added to noise.  The optimal SNR A is drawn from a density ~ A^-2 in [4, 40] instead of the
    astrophysical A^-4, to have more loud signals; the weight corrects for this and for the volume rho_opt^3 in which each
    source is visible."""

    def __init__(self, S, sigma, seed=7, n_draw=4000):
        # draw for the 4000 injections of the paper, and use the first len(S)
        rng = np.random.default_rng(seed); n = len(S); u = rng.uniform(size=n_draw)[:n]
        self.S = S; self.snr = 1 / (1 / 4.0 - u * (1 / 4.0 - 1 / 40.0)); self.t0 = rng.uniform(0, wf.DT, n_draw)[:n]
        w = sigma ** 3 * self.snr ** -2.0; self.weight = w / w.mean()

    def data(self, i):
        return self.snr[i] * self.S[i] * np.exp(-2j * np.pi * wf.FREQS * self.t0[i]).astype(np.complex64) + noise(10 ** 6 + i)


def loudest_per_bin(statistic):
    """Largest statistic in every bin of 256 samples (one background trigger), and its sample."""
    x = statistic.reshape(-1, BIN); return x.max(1), x.argmax(1) + BIN * np.arange(len(x))


def shift(d, t):
    """Data shifted in time such that <filter|d>(t) becomes the plain sum over frequencies."""
    return (d * np.exp(2j * np.pi * wf.FREQS * t)).astype(np.complex64)


def chi2_penalty(x, templates, n_bins=16):
    """Signal-consistency test (App. E): decrease of the squared SNR of the best-fitting template when the SNRs of the
    candidate templates (rows, unit norm) are reweighted by their power chi^2.  x: data at the trigger time."""
    if not len(templates):
        return 0.
    rho2, new = np.empty(len(templates)), np.empty(len(templates))
    for a, T in enumerate(templates):
        c = np.cumsum(np.abs(T) ** 2); edges = np.searchsorted(c / c[-1], np.arange(1, n_bins) / n_bins)
        z = np.add.reduceat(x * T.conj(), np.r_[0, edges])          # contributions of bins with equal template power
        chi2 = n_bins * np.sum(np.abs(z - z.sum() / n_bins) ** 2) / (2 * n_bins - 2)
        rho2[a] = np.abs(z.sum()) ** 2; new[a] = rho2[a] * (1 if chi2 <= 1 else ((1 + chi2 ** 3) / 2) ** (-1 / 3))
    return rho2.max() - new.max()


def best_library_templates(x, search, B, n=20):
    """The n pairs (library point, orientation) with the largest overlap with the data, as frequency-domain templates."""
    Y = np.einsum('jrk,k->jr', search.Q.conj(), B.conj() @ x); rho = np.abs(np.einsum('jr,jre->je', Y, search.templates))
    j, e = np.divmod(np.argsort(rho.ravel())[::-1][:n], rho.shape[1])
    T = np.einsum('crk,cr->ck', search.Q[j].conj(), search.templates[j, :, e]).conj() @ B
    return T / np.linalg.norm(T, axis=1, keepdims=True)
