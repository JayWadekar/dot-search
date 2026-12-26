"""SVD basis and library of intrinsic points (Sec. II B)."""
import multiprocessing as mp
import numpy as np
from threadpoolctl import threadpool_limits
from . import waveforms as wf

TIME_SHIFTS = np.arange(-3e-3, 3e-3 + 1e-9, 2.5e-4)       # time shifts [s] when comparing signals with library points


# ------------------------------------------------------------------------------------------------- parallel waveforms
_job = {}


def _pool(n_cores):
    """Worker processes with one thread each (the waveform library would otherwise start its own threads in every one)."""
    return mp.get_context('fork').Pool(n_cores, initializer=threadpool_limits, initargs=(1,))


def _signal_job(i):
    return wf.signal(_job['theta'][i], _job['epsilon'][i], _job['region'])


def signals(theta, epsilon, region, n_cores=8):
    """Whitened unit-norm signals (n, n_freq) and their optimal SNRs at a fixed distance (n,)."""
    _job.update(theta=theta, epsilon=epsilon, region=region)
    with _pool(n_cores) as pool:
        out = pool.map(_signal_job, range(len(theta)), chunksize=8)
    return np.stack([o[0] for o in out]), np.array([o[1] for o in out])


# ------------------------------------------------------------------------------------------------- SVD basis
def svd_basis(S, n_svd):
    """Leading right singular vectors of the training signals S (rows), and all squared singular values.

    We diagonalize the small matrix S S^dagger (n_signals^2) instead of decomposing S directly.
    """
    lam, U = np.linalg.eigh((S @ S.conj().T).astype(np.complex128))
    lam, U = lam[::-1], U[:, ::-1]
    B = (U[:, :n_svd].conj().T.astype(np.complex64) @ S) / np.sqrt(lam[:n_svd])[:, None].astype(np.float32)
    return np.ascontiguousarray(B.astype(np.complex64)), lam


# ------------------------------------------------------------------------------------------------- candidate points
def _orientations(n):
    """n orientations spread evenly over the sphere (golden-angle spiral)."""
    k = np.arange(n) + 0.5
    return np.arccos(1 - 2 * k / n), (np.pi * (1 + 5 ** 0.5) * k) % (2 * np.pi)


def _mode_job(i):
    theta, B, (iota, phi) = _job['theta'][i], _job['basis'], _job['orientations']
    slope = wf.arrival_time(theta[0], theta[1], theta[4], theta[7], _job['region'])
    C = np.array([[h.astype(np.complex64) @ B.conj().T for h in wf.polarizations(theta, a, p, slope)] for a, p in zip(iota, phi)])
    return wf.mode_vectors(C[:, 0].astype(np.complex128), C[:, 1].astype(np.complex128), iota, phi)


def mode_coefficients(theta, B, region, n_orientations=48, n_cores=8):
    """The 42 mode vectors of every point in the SVD basis, M_theta: (n, 42, N_SVD).  Any n_orientations >= 21 gives the
    same result, up to rounding."""
    _job.update(theta=theta, basis=B, orientations=_orientations(n_orientations), region=region)
    with _pool(n_cores) as pool:
        return np.stack(pool.map(_mode_job, range(len(theta)), chunksize=2))


def compress(M, r):
    """Truncate the mode vectors of each point to rank r: M_theta ~= W_theta Q_theta, Eq. (3).

    Q: (n, r, N_SVD) with orthonormal rows, ordered by the power they carry; W: (n, 42, r).
    """
    U, s, Vh = np.linalg.svd(M, full_matrices=False)
    return Vh[:, :r], U[:, :, :r] * s[:, None, :r]


# ------------------------------------------------------------------------------------------------- greedy placement
def shift_matrices(B, shifts):
    """Matrices T with c(t) = c T: coefficients in the basis of a signal shifted in time by t."""
    return np.stack([(B * np.exp(2j * np.pi * wf.FREQS * t)[None]) @ B.conj().T for t in shifts])


def _templates(W, kappa):
    """Normalized conjugate templates of one point in its own r-dimensional basis: (r, n_epsilon)."""
    v = kappa @ W
    return (v / np.linalg.norm(v, axis=1, keepdims=True)).conj().T


def place(M, Q, W, B, match=0.95, n_test=8, n_orientations=256, seed=17):
    """Greedy library: go through the candidates in random order and add a candidate if any of its n_test randomly
    oriented signals matches all points added so far by less than `match`.  Returns the indices of the library points.

    The match is maximized over time and over n_orientations physical orientations of the library point.
    """
    n, r, K = Q.shape; rng = np.random.default_rng(seed); T = shift_matrices(B, TIME_SHIFTS); nt = len(T)
    kap = wf.kappa(wf.draw_extrinsic(n_orientations, rng)); wf.draw_extrinsic(2048, rng)
    V = np.einsum('nei,nik->nek', wf.kappa(wf.draw_extrinsic(n * n_test, rng)).reshape(n, n_test, 42), M).reshape(-1, K)
    V /= np.linalg.norm(V, axis=1, keepdims=True)
    covered = np.zeros(len(V)); library = []
    for i in np.random.default_rng(23).permutation(n):
        if covered[i * n_test:(i + 1) * n_test].min() >= match:
            continue
        library.append(i)
        A = np.einsum('tkl,ml->ktm', T, Q[i].conj()).reshape(K, -1); templates = _templates(W[i], kap)
        todo = np.nonzero(covered < match)[0]
        for u in np.array_split(todo, len(todo) // 4000 + 1):
            Y = (V[u] @ A).reshape(len(u), nt, r)
            bound = np.sqrt((np.abs(Y) ** 2).sum(2).max(1))         # match with any vector of the subspace: an upper bound
            m = bound > covered[u]
            if m.any():
                x = np.abs(Y[m].reshape(-1, r) @ templates).reshape(m.sum(), -1).max(1)
                covered[u[m]] = np.maximum(covered[u[m]], x)
    return np.array(library)


def population_weights(Q, B, S_population):
    """w_theta: fraction of population signals for which each library point is the best match (at least half a signal)."""
    J, r, K = Q.shape; V = (S_population @ B.conj().T).astype(np.complex128); V /= np.linalg.norm(V, axis=1, keepdims=True)
    QH = Q.reshape(J * r, K).conj().T.astype(np.complex64); best, arg = np.zeros(len(V)), np.zeros(len(V), int)
    for T in shift_matrices(B, np.arange(-3e-3, 3e-3 + 1e-9, 5e-4)):
        for c in np.array_split(np.arange(len(V)), len(V) // 4000 + 1):
            x = (np.abs((V[c] @ T).astype(np.complex64) @ QH) ** 2).reshape(len(c), J, r).sum(2)
            j = x.argmax(1); x = x[np.arange(len(c)), j]; u = x > best[c]
            best[c[u]], arg[c[u]] = x[u], j[u]
    w = np.maximum(np.bincount(arg, minlength=J).astype(float), 0.5)
    return w / w.sum()


def effectualness(S, B, Q, W, n_orientations=2048, seed=17):
    """Match of each unit-norm signal (rows of S) with its best library point, maximized over time and orientation."""
    rng = np.random.default_rng(seed); wf.draw_extrinsic(256, rng); kap = wf.kappa(wf.draw_extrinsic(n_orientations, rng))
    J, r, K = Q.shape; templates = np.stack([_templates(w, kap) for w in W]); out = np.empty(len(S))
    shifts = np.arange(-5e-3, 5e-3 + 1e-9, 2.5e-4); QH = Q.reshape(J * r, K).conj().T
    E = np.exp(2j * np.pi * np.outer(shifts, wf.FREQS)).astype(np.complex64)
    for i, s in enumerate(S):
        Y = ((E * s) @ B.conj().T @ QH).reshape(-1, r)              # (time shift, point) x r
        bound = np.sqrt((np.abs(Y) ** 2).sum(1)); best = 0.
        for o in np.argsort(-bound):                                # stop once no other subspace can do better
            if bound[o] <= best:
                break
            best = max(best, np.abs(Y[o] @ templates[o % J]).max())
        out[i] = best
    return out
