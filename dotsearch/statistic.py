"""The dot-search detection statistic (Secs. II C and III): SVD energy cut, search for theta_star, local marginalization.

Input: the filter outputs z_k(t) = <b_k|d>(t) of the data with the N_SVD basis vectors, as an array Z (time, N_SVD).
"""
import numpy as np
import numba
from scipy.special import i0e, logsumexp
from . import waveforms as wf

A_MIN = 4.0                                  # smallest optimal SNR in the amplitude prior p(A) ~ A^-4
RHO_GRID = np.linspace(0, 40, 8001)


def amplitude_phase_marginalization():
    """Table of g(|rho|), Eq. (5): the likelihood ratio marginalized over the amplitude A and the overall phase."""
    A = np.linspace(A_MIN, 60, 4000); x = np.outer(RHO_GRID, A)
    integrand = np.log(3 * A_MIN ** 3) - 4 * np.log(A) - A ** 2 / 2 + np.log(i0e(x)) + x
    return (logsumexp(integrand, axis=1) + np.log(A[1] - A[0])).astype(np.float32)


@numba.njit(parallel=True, fastmath=True, cache=True)
def _log_likelihood(Y, templates, log_prior, points, g, inv_step, out):
    """L_theta(t) of Eq. (6) for the library points `points[t]`.

    Y (time, point, r): y_theta = conj(Q_theta) z.  templates (J, r, n_eps): conj(v)/|v|.  log_prior (J, n_eps): ln pi.
    One product of length r gives the SNR rho at each orientation.  The sum over orientations keeps a running maximum, so
    that the exponentials do not overflow.
    """
    n_time, n_points, r = Y.shape; n_eps = templates.shape[2]; last = len(g) - 1
    for t in numba.prange(n_time):
        for a in range(n_points):
            j = points[t, a]; top = np.float32(-1e30); total = np.float32(0.)
            for e in range(n_eps):
                re = np.float32(0.); im = np.float32(0.)
                for k in range(r):
                    y = Y[t, a, k]; b = templates[j, k, e]
                    re += y.real * b.real - y.imag * b.imag
                    im += y.real * b.imag + y.imag * b.real
                v = g[min(int(np.sqrt(re * re + im * im) * inv_step), last)] + log_prior[j, e]
                if v > top:
                    total = total * np.exp(top - v) + np.float32(1.); top = v
                else:
                    total += np.exp(v - top)
            out[t, a] = top + np.log(total)


class DotSearch:
    """Two-stage statistic for a library (Q, W, weights); see library.py for the meaning of these arrays."""

    def __init__(self, Q, W, weights, n_epsilon=256, m_local=64, subspaces=None, seed=99):
        self.Q = np.ascontiguousarray(Q.astype(np.complex64)); self.J, self.r, self.K = Q.shape
        self.m = min(m_local, self.J); self.subspaces = subspaces
        # orientation draws, shared by all points.  v = kappa(epsilon) W_theta gives the template in the basis Q_theta
        v = np.einsum('ei,jir->jre', wf.kappa(wf.draw_extrinsic(n_epsilon, np.random.default_rng(seed))), W)
        norm2 = (np.abs(v) ** 2).sum(1)
        self.templates = np.ascontiguousarray((v.conj() / np.sqrt(norm2)[:, None]).astype(np.complex64))
        # prior pi ~ w_theta |v|^3: louder orientations are visible in a larger volume
        lp = 1.5 * np.log(norm2) + np.log(weights)[:, None]
        self.log_prior = (lp - logsumexp(lp)).astype(np.float32)
        # dominant direction u_theta of each point and, for every point, all points ordered by their similarity to it
        u = self.Q[:, 0]; self.u = np.ascontiguousarray(u.conj().T)
        self.neighbours = np.argsort(-np.abs(Q[:, 0] @ Q[:, 0].conj().T), axis=1)[:, :self.m]
        self.g = amplitude_phase_marginalization(); self.inv_step = np.float32(1 / (RHO_GRID[1] - RHO_GRID[0]))

    def energy(self, Z):
        """Statistic of the SVD energy cut (Sec. III A): E_5, or the largest energy in any of the subspaces P_c."""
        if self.subspaces is None:
            return (np.abs(Z[:, :5]) ** 2).sum(1)
        P = self.subspaces; PH = P.reshape(-1, self.K).conj().T
        return np.concatenate([(np.abs(z @ PH) ** 2).reshape(len(z), len(P), -1).sum(2).max(1) for z in np.array_split(Z, len(Z) // 65536 + 1)])

    def find_theta_star(self, Z):
        """Library point whose dominant direction fits the data best (Sec. III B)."""
        return np.concatenate([(np.abs(z @ self.u) ** 2).argmax(1) for z in np.array_split(Z, len(Z) // 8192 + 1)])

    def marginalize(self, Z, points):
        """2 ln sum_theta exp(L_theta) over the library points `points` (time, m)."""
        out = np.empty(len(Z), np.float32)
        for c in np.array_split(np.arange(len(Z)), len(Z) * points.shape[1] // 200000 + 1):
            Y = np.einsum('tk,tark->tar', Z[c], self.Q[points[c]].conj(), optimize=True)
            L = np.empty(points[c].shape, np.float32)
            _log_likelihood(np.ascontiguousarray(Y), self.templates, self.log_prior, points[c], self.g, self.inv_step, L)
            out[c] = 2 * logsumexp(L, axis=1)
        return out

    def local(self, Z):
        """Marginalize over the m points nearest to theta_star."""
        return self.marginalize(Z, self.neighbours[self.find_theta_star(Z)])

    def full(self, Z):
        """Marginalize over the whole library (the reference that the two-stage statistic approximates)."""
        return self.marginalize(Z, np.broadcast_to(np.arange(self.J), (len(Z), self.J)))

    def __call__(self, Z, energy_threshold, second_stage='local'):
        """Statistic at every sample; -inf where the energy is below the threshold (no second stage there)."""
        out = np.full(len(Z), -np.inf, np.float32); keep = self.energy(Z) >= energy_threshold
        if keep.any():
            out[keep] = getattr(self, second_stage)(Z[keep])
        return out


# ------------------------------------------------------------------------------------------------- subspaces of the cut
def k_subspaces(V, n_clusters=16, dim=5, n_iter=15, seed=0):
    """Cluster unit vectors V around `n_clusters` subspaces of dimension `dim` (App. D): alternate between fitting each
    cluster's subspace (its leading right singular vectors) and assigning each vector to the subspace that captures most
    of it."""
    rng = np.random.default_rng(seed); label = rng.integers(0, n_clusters, len(V))
    for _ in range(n_iter):
        P = []
        for c in range(n_clusters):
            X = V[label == c]
            if len(X) < dim:
                X = V[rng.choice(len(V), 4 * dim)]
            P.append(np.linalg.svd(X, full_matrices=False)[2][:dim])
        P = np.stack(P); new = (np.abs(np.einsum('nk,crk->ncr', V, P.conj())) ** 2).sum(2).argmax(1)
        if np.all(new == label):
            break
        label = new
    return P.astype(np.complex64)


def cut_subspaces(S, B, n_clusters=16, dim=5):
    """Subspaces of the energy cut from training signals S: cluster their basis coefficients at the time of peak energy."""
    C = np.stack([(S * np.exp(2j * np.pi * wf.FREQS * t).astype(np.complex64)) @ B.conj().T for t in np.arange(-4, 5) * wf.DT / 2], axis=1)
    V = C[np.arange(len(C)), (np.abs(C) ** 2).sum(2).argmax(1)]
    return k_subspaces(V / np.linalg.norm(V, axis=1, keepdims=True), n_clusters, dim)
