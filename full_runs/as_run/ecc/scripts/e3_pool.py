"""E3: candidate pool for the eccentric mode-subspace library.
Each candidate: intrinsic (m1, m2, s1z, s2z) from the BBH_4 population (POP=1 training half), e ~ U(0, E_MAX) (kind E)
or e = 0 (CHM, C22); modes M(ell_n) on N_ELL mean anomalies (rotation unwrapped along the grid), projected on the
first K vectors of the basis of BKIND. Stored C (n, N_ELL, 42, K) complex64.
Usage: POP=1 e3_pool.py KIND BKIND N K N_ELL [ncores]"""
import sys, os, time
import numpy as np
import multiprocessing as mp
import esw
kind, bkind, NP, K, NELL = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
NC = int(sys.argv[6]) if len(sys.argv) > 6 else 50
B, _ = esw.cached_basis(esw.IB, 8000, 12, 400, bkind)
BKH = np.ascontiguousarray(B[:K].conj().T.astype(np.complex128))
ELLS = 2 * np.pi * np.arange(NELL) / NELL


def one(row):
    out = np.zeros((NELL, 42, K), np.complex64)
    try:
        Ms, ph = [], []
        for ell in ELLS:
            M, p = esw.fd_modes([*row[:5], ell], esw.KIND_MODES[kind], rotate_peak=False); Ms.append(M @ BKH); ph.append(p)
        d = np.unwrap(np.array(ph)) / 2
        for n in range(NELL):
            out[n] = esw.rotate(Ms[n], d[n])
        return out, True
    except Exception:
        return out, False


if __name__ == '__main__':
    t0 = time.time()
    rows, _ = esw.draw_rows(esw.IB, 'train', NP, 5, kind)
    with mp.get_context('fork').Pool(NC, initializer=esw.init_worker, initargs=(esw.IB,)) as p:
        res = p.map(one, list(rows), chunksize=2)
    ok = np.array([r[1] for r in res]); C = np.stack([r[0] for r in res])[ok]
    path = f'{esw.EPROJ}/cache/pool_BBH_{esw.IB}_{kind}_b{bkind}_{"pop_" if esw.pfw.POP else ""}e{esw.E_MAX}_n{NP}_K{K}_nl{NELL}.npz'
    np.savez(path, C=C, rows=rows[ok], ells=ELLS)
    print('done', C.shape, 'failed', int((~ok).sum()), f'{time.time()-t0:.0f}s', path, flush=True)
