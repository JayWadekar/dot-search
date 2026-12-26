"""Subspace-cluster gate (k-subspaces of coverage training peak vectors, as in p5_gate.py).
get_P(IB, K, C, r) -> (C, r, K) complex64 orthonormal rows; cached in cache/p5_SUBP_BBH{IB}_K{K}_{C}x{r}.npy.
gate(Z, P) = max_c ||P_c z||^2."""
import os
import numpy as np
import pfw


def ksubspaces(V, Cn, r, iters=15, seed=0):
    rg = np.random.default_rng(seed); lab = rg.integers(0, Cn, len(V)); P = None
    for _ in range(iters):
        P = []
        for c in range(Cn):
            X = V[lab == c]
            if len(X) < r:
                X = V[rg.choice(len(V), 4 * r)]
            _, _, vh = np.linalg.svd(X, full_matrices=False); P.append(vh[:r])
        P = np.stack(P)
        new = (np.abs(np.einsum('nk,crk->ncr', V, P.conj())) ** 2).sum(axis=2).argmax(axis=1)
        if np.all(new == lab):
            break
        lab = new
    return P.astype(np.complex64)


def get_P(IB, K, C=16, r=5):
    path = f'{pfw.PPROJ}/cache/p5_SUBP_BBH{IB}_K{K}_{C}x{r}.npy'
    if os.path.exists(path):
        return np.load(path)
    V = np.load(f'{pfw.PPROJ}/cache/p5_Vtr_BBH{IB}_K{K}.npy')       # written by p5_gate.py
    V = V / np.linalg.norm(V, axis=1, keepdims=True)
    P = ksubspaces(V, C, r); np.save(path, P)
    return P


def gate(Z, P):
    PH = np.ascontiguousarray(P.reshape(-1, P.shape[2]).conj().T)
    out = np.empty(len(Z), np.float32)
    for s in range(0, len(Z), 65536):
        y = np.abs(Z[s:s + 65536] @ PH) ** 2
        out[s:s + 65536] = y.reshape(len(y), P.shape[0], -1).sum(axis=2).max(axis=1)
    return out
