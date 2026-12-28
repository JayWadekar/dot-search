"""The two template-bank searches that we compare with (Sec. IV A): (2,2)-only, and IAS-HM.

Parts of this file (mode_filters, hm_statistic) are adapted from the IAS search pipeline (Venumadhav, Zackay, Roulet, Dai,
Zaldarriaga, Wadekar et al.; arXiv:2310.15233, arXiv:2405.17400).  The bank itself (data/inputs/bbh*_ias_bank.npz) is part
of the O4 template bank of that pipeline.  Included with the agreement of the authors; see README.md.
"""
import numpy as np
import numba
from . import waveforms as wf


OWN_SUB_BANKS = {2: (0, 1, 2), 4: (2, 3), 7: (3, 4)}         # of each region, among those in data/inputs/bbh*_ias_bank.npz


class TemplateBank:
    """Templates of the sub-banks of one region: filters (n_templates, 3, n_freq) for the (2,2), (3,3) and (4,4)
    harmonics, whitened and orthonormalized; log_prior: astrophysical prior of each template.
    neighbours: also use the sub-banks of the adjacent regions that overlap this one (names ending in _ext in data/)."""

    def __init__(self, region, neighbours=False):
        with np.load(wf.INPUTS / f'bbh{region.number}_ias_bank.npz') as z:
            self.parts = [{k.split('_', 1)[1]: z[k] for k in z.files if k.startswith(f'{i}_')} for i in range(len(z['names']))]
        self.filters = np.concatenate([orthonormalize(mode_filters(p)) for p in self.parts])
        self.log_prior = np.concatenate([p['log_prior'] for p in self.parts])
        self.sub_bank = np.repeat(np.arange(len(self.parts)), [len(p['log_prior']) for p in self.parts])
        if not neighbours:
            m = np.isin(self.sub_bank, OWN_SUB_BANKS[region.number]); self.filters, self.log_prior, self.sub_bank = self.filters[m], self.log_prior[m], self.sub_bank[m]

    def statistics(self, correlate, n_time, floor=22.0, n_chunk=64, harmonics=True):
        """(2,2)-only and IAS-HM statistics at n_time samples (IAS-HM only if `harmonics`).

        correlate(filters) must return <filter|d>(t) as an array (n_filters, n_time); we call it for a few templates at a time.
        (2,2)-only: max over templates of |z_22|^2 + 2 ln prior.
        IAS-HM: marginalize over the amplitude ratios of the harmonics and the orbital phase, maximize over templates with
        their prior.  Templates with |z_22|^2 + |z_33|^2 + |z_44|^2 < floor cannot give a significant trigger; we skip them.
        """
        best22, best_hm = np.full((2, n_time), -np.inf); n_filters = 3 if harmonics else 1
        for start in range(0, len(self.filters), n_chunk):
            j = np.arange(start, min(start + n_chunk, len(self.filters)))
            Z = correlate(self.filters[j, :n_filters].reshape(-1, self.filters.shape[2])).reshape(len(j), n_filters, n_time); P = np.abs(Z) ** 2
            np.maximum(best22, (P[:, 0] + 2 * self.log_prior[j, None]).max(0), out=best22)
            if harmonics:
                # the statistic of a template cannot exceed sum_m |z_m|^2 + 2 ln prior.  Score the template with the largest
                # bound at each time first, then only those that can still exceed it (the result is exact)
                P = P.sum(1); bound = np.where(P > floor, P + 2 * self.log_prior[j, None], -np.inf); first = bound.argmax(0)
                for k, t in ((first, np.arange(n_time)), (None, None)):
                    if k is None:
                        k, t = np.nonzero(bound > best_hm); m = k != first[t]
                    else:
                        m = bound[k, t] > best_hm
                    k, t = k[m], t[m]; np.maximum.at(best_hm, t, self.score_hm(Z[k, :, t], j[k]))
        return best22, best_hm

    def score_hm(self, z, j):
        """IAS-HM statistic of single triggers: z = (z22, z33, z44) (n, 3) of the templates j (n,)."""
        out = np.empty(len(j))
        for b in np.unique(self.sub_bank[j]):
            m = self.sub_bank[j] == b; out[m] = hm_statistic(z[m], self.parts[b]) + 2 * self.log_prior[j[m]]
        return out

    def best_templates_22(self, x, n=20):
        """The n (2,2) templates with the largest SNR; x: data at the trigger time."""
        f = self.filters[:, 0]
        return f[np.argsort(np.abs(f.conj() @ x))[::-1][:n]]

    def best_templates_hm(self, x, n=20, floor=22.0):
        """The n templates with the largest IAS-HM statistic, each as the best-fitting combination of its harmonics."""
        Z = (self.filters.reshape(-1, len(x)).conj() @ x).reshape(-1, 3); j = np.nonzero((np.abs(Z) ** 2).sum(1) > floor)[0]
        j = j[np.argsort(self.score_hm(Z[j], j))[::-1][:n]]; T = np.einsum('cm,cmf->cf', Z[j], self.filters[j])
        return T / np.linalg.norm(T, axis=1, keepdims=True)


def mode_filters(p):
    """Frequency-domain (2,2), (3,3), (4,4) harmonics of each template: average amplitude and a phase that is a linear
    combination of a few basis functions, psi(f) = mean(f) + sum_a c_a basis_a(f)."""
    psi = p['coeffs'] @ p['basis'] / p['weights'] + p['mean_phase']; c = p['coeffs_hm']
    # the phase of the (l, m) harmonic is close to m/2 times that of the (2,2) at the frequency 2f/m; the bank stores the
    # remaining difference and a constant phase
    psi33 = 1.5 * psi + c[:, 2:5] @ p['basis_hm'][:3] / p['weights'] + p['mean_phase_hm'][0] + c[:, :1]
    psi44 = 2.0 * psi + c[:, 5:8] @ p['basis_hm'][3:] / p['weights'] + p['mean_phase_hm'][1] + c[:, 1:2]
    A = p['amplitudes']; h = np.empty((len(psi), 3, len(wf.FREQS)), np.complex128)
    for k, (stretch, ph) in enumerate(((1.0, psi), (1.5, psi33), (2.0, psi44))):
        amplitude = np.interp(wf.FREQS, A[:, 0], A[:, k + 1], left=0, right=0) * wf.WHITENING
        for j in range(len(ph)):
            h[j, k] = amplitude * np.exp(1j * np.interp(wf.FREQS, p['f'] * stretch, ph[j]))
    return h


def orthonormalize(h):
    """Make the three harmonics of each template orthonormal, starting from the (2,2)."""
    out = np.empty(h.shape, np.complex64)
    for j, x in enumerate(h):
        G = x @ x.conj().T
        L = np.linalg.cholesky(np.linalg.inv(G[::-1, ::-1]))[::-1, ::-1]
        out[j] = L.conj().T @ x
    return out


def hm_statistic(z, part, n_phase=32, n_eff=2):
    """IAS-HM statistic of single triggers z = (z22, z33, z44), arXiv:2405.17400, marginalized over the orbital phase.

    For amplitude ratios (r33, r44) drawn from the population and orbital phase phi, the likelihood maximized over the
    overall amplitude and phase is L = |z22 + r33 z33 e^{-i phi} + r44 z44 e^{-2i phi}|^2 / [2 (1 + r33^2 + r44^2)].
    n_eff = 2 tempers the average as in the IAS pipeline (as if a second detector had seen the same signal).
    """
    r33, r44, w = part['ratios'].T; w = w / w.sum(); r33 = r33 * part['ratio_scale'][0]; r44 = r44 * part['ratio_scale'][1]
    e = np.exp(-2j * np.pi * np.arange(n_phase) / n_phase)
    factor = n_eff / (2 * (1 + r33 ** 2 + r44 ** 2)); log_weight = np.log(w) - np.log(n_phase)
    return 2 / n_eff * _log_marginal(np.ascontiguousarray(z).astype(np.complex128), r33[:, None] * e, r44[:, None] * e ** 2, factor, log_weight)


@numba.njit(parallel=True, fastmath=True, cache=True)
def _log_marginal(z, a33, a44, factor, log_weight):
    """ln sum over amplitude ratios s and phases p of exp(log_weight_s + factor_s |z22 + a33_sp z33 + a44_sp z44|^2)."""
    out = np.empty(len(z)); n_ratio, n_phase = a33.shape
    for n in numba.prange(len(z)):
        top, total = -1e300, 0.
        for s in range(n_ratio):
            for p in range(n_phase):
                x = z[n, 0] + a33[s, p] * z[n, 1] + a44[s, p] * z[n, 2]
                v = factor[s] * (x.real * x.real + x.imag * x.imag) + log_weight[s]
                if v > top:                                         # keep the largest exponent apart to avoid overflow
                    total = total * np.exp(top - v) + 1.; top = v
                else:
                    total += np.exp(v - top)
        out[n] = top + np.log(total)
    return out
