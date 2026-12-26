"""Precessing mode-subspace library (exact orientation dependence).

For one intrinsic point, LAL's XPHM polarizations satisfy exactly (held-out error ~4e-7, ylm_fit_test.py)
   a = h+ - i hx = sum_lm Y_lm(iota, pi/2 - phi_ref) A_lm,   b = h+ + i hx = sum_lm conj(Y_lm) B_lm,  l = 2..4.
Strain s = F+ h+ + Fx hx = 1/2 (F+ + iFx) a + 1/2 (F+ - iFx) b, i.e. s = c(e) . [A; B] with the
42-dim extrinsic coefficient c(e) = [1/2 (F+ + iFx) Y_lm, 1/2 (F+ - iFx) conj(Y_lm)] shared by all points.
Per point: M_j = [A; B] (42 x K, basis coefficients) -> SVD M_j = U S Vh; Q_j = Vh[:r] (orthonormal rows),
W_j = (U S)[:, :r] (42 x r) so that s_je = (c_e W_j) Q_j, ||s_je|| = ||c_e W_j||.
"""
import numpy as np
import lal

LM = [(l, m) for l in (2, 3, 4) for m in range(-l, l + 1)]


def ylm(iota, phi_ref):
    az = np.pi / 2 - np.asarray(phi_ref)
    return np.array([[lal.SpinWeightedSphericalHarmonic(float(i), float(a), -2, l, m) for (l, m) in LM]
                     for i, a in zip(np.atleast_1d(iota), np.atleast_1d(az))])


def ext_coeffs(ext):
    """ext rows [iota, phi_ref, F+, Fx] -> c (n, 42)."""
    Y = ylm(ext[:, 0], ext[:, 1])
    return np.c_[0.5 * (ext[:, 2] + 1j * ext[:, 3])[:, None] * Y, 0.5 * (ext[:, 2] - 1j * ext[:, 3])[:, None] * Y.conj()]


def modes_from_pool(C, iota, phi):
    """C (n, 2 n_o, K) polarization coefficients at the pool orientations -> M (n, 42, K)."""
    Y = ylm(iota, phi)                                    # n_o x 21
    Pa = np.linalg.pinv(Y); Pb = np.linalg.pinv(Y.conj())
    hp, hc = C[:, 0::2].astype(np.complex128), C[:, 1::2].astype(np.complex128)
    A = np.einsum('lo,nok->nlk', Pa, hp - 1j * hc)
    B = np.einsum('lo,nok->nlk', Pb, hp + 1j * hc)
    return np.concatenate([A, B], axis=1)


def compress(M, r):
    n, _, K = M.shape
    Q = np.zeros((n, r, K), np.complex128); W = np.zeros((n, M.shape[1], r), np.complex128); resid = np.zeros(n)
    for j in range(n):
        U, s, vh = np.linalg.svd(M[j], full_matrices=False)
        Q[j] = vh[:r]; W[j] = U[:, :r] * s[:r]; resid[j] = 1 - np.sum(s[:r] ** 2) / np.sum(s ** 2)
    return Q, W, resid
